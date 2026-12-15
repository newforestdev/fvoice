import CoreML
import Foundation

let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let count = Int(try String(contentsOf: dir.appendingPathComponent("count"), encoding: .utf8))!
let cpu = CommandLine.arguments.contains("--cpu")
let config = MLModelConfiguration()
config.computeUnits = cpu ? .cpuOnly : .cpuAndNeuralEngine

// MLX exports two consecutive 1024-channel rows. Core ML uses [1,1024,1,2].
func read(_ name: String) throws -> [Float] {
  let data = try Data(contentsOf: dir.appendingPathComponent(name + ".npy"))
  let offset = 10 + Int(data[8]) + 256 * Int(data[9])
  precondition(data.count == offset + 2048 * 4)
  return data.dropFirst(offset).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

struct Pair {
  let model: MLModel
  let input: MLMultiArray
  let features: MLDictionaryFeatureProvider
  let x: [[Float]]
  let y: [[Float]]
  init(_ i: Int, _ m: MLModel) throws {
    model = m
    input = try MLMultiArray(shape: [1, 1024, 1, 2], dataType: .float32)
    features = try MLDictionaryFeatureProvider(dictionary: ["input": input])
    x = try (0..<count).map { try read("x\(i)-\($0)") }
    y = try (0..<count).map { try read("y\(i)-\($0)") }
  }
  func put(_ k: Int) {
    let p = input.dataPointer.assumingMemoryBound(to: Float.self)
    for j in 0..<1024 {
      p[j * 2] = x[k][j]
      p[j * 2 + 1] = x[k][1024 + j]
    }
  }
  func predict() throws -> MLMultiArray {
    try model.prediction(from: features).featureValue(for: "output")!.multiArrayValue!
  }
  func unpack(_ output: MLMultiArray, _ dst: inout [Float]) {
    let p = output.dataPointer.assumingMemoryBound(to: Float.self)
    let c = output.strides[1].intValue
    let t = output.strides[3].intValue
    for j in 0..<1024 {
      dst[j] = p[j * c]
      dst[1024 + j] = p[j * c + t]
    }
  }
}

func run(_ pairs: [Pair]) throws {
  var dst = [Float](repeating: 0, count: 2048)
  var peak = 0.0
  var err = 0.0
  var power = 0.0
  for (index, p) in pairs.enumerated() {
    var localError = 0.0
    var localPower = 0.0
    for k in 0..<count {
      p.put(k)
      let output = try p.predict()
      precondition(output.dataType == .float32 && output.count == 2048)
      p.unpack(output, &dst)
      for j in 0..<2048 {
        let ref = Double(p.y[k][j])
        let delta = Double(dst[j]) - ref
        precondition(delta.isFinite)
        peak = max(peak, abs(delta))
        localError += delta * delta
        localPower += ref * ref
        err += delta * delta
        power += ref * ref
      }
    }
    print(
      "module", index, "relative_L2", sqrt(localError / localPower), "rmse",
      sqrt(localError / Double(count * 2048)))
  }
  print(
    "accuracy", "peak", peak, "RMSE", sqrt(err / Double(count * pairs.count * 2048)), "relative_L2",
    sqrt(err / power))
  var checksum = 0.0
  for pass in 0..<24 {
    for full in [pass % 2 == 0, pass % 2 != 0] {
      let k = pass % count
      if !full { for pair in pairs { pair.put(k) } }
      let start = DispatchTime.now().uptimeNanoseconds
      for pair in pairs {
        try autoreleasepool {
          if full { pair.put(k) }
          let output = try pair.predict()
          if full {
            pair.unpack(output, &dst)
            checksum += Double(dst[pass])
          } else {
            checksum += Double(output.dataPointer.assumingMemoryBound(to: Float.self).pointee)
          }
        }
      }
      let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
      print("\(cpu ? "cpu" : "ane"),\(pairs.count),\(full ? "copy" : "predict"),\(pass),\(ms)")
    }
  }
  print("checksum", checksum)
}

let sample = [0, 1, 22, 23, 46, 47]
func grouped(_ model: MLModel) throws {
  let pairs = try sample.map { try Pair($0, model) }
  var inputs = [String: MLMultiArray]()
  for (id, p) in zip(sample, pairs) { inputs["input\(id)"] = p.input }
  let features = try MLDictionaryFeatureProvider(dictionary: inputs)
  var dst = [Float](repeating: 0, count: 2048)
  var err = 0.0
  var power = 0.0
  for pass in 0..<(count + 24) {
    let k = pass % count
    for pair in pairs { pair.put(k) }
    let start = DispatchTime.now().uptimeNanoseconds
    let outputs = try model.prediction(from: features)
    let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    if pass >= count {
      print("ane,6,grouped,\(pass-count),\(ms)")
      continue
    }
    for (id, pair) in zip(sample, pairs) {
      pair.unpack(outputs.featureValue(for: "output\(id)")!.multiArrayValue!, &dst)
      for j in 0..<2048 {
        let ref = Double(pair.y[k][j])
        let delta = Double(dst[j]) - ref
        err += delta * delta
        power += ref * ref
      }
    }
  }
  print("accuracy grouped relative_L2", sqrt(err / power))
}
let group = CommandLine.arguments.contains("--group")
var pairs: [Pair] = []

for i in group ? [0] : (CommandLine.arguments.contains("--six") ? sample : Array(0..<48)) {
  let file = dir.appendingPathComponent(group ? "group.mlmodelc" : "ff\(i).mlmodelc")
  if !cpu {
    let plan = try await MLComputePlan.load(contentsOf: file, configuration: config)
    if case .neuralNetwork(let net) = plan.modelStructure {
      for layer in net.layers {
        let device: String
        switch plan.deviceUsage(for: layer)?.preferred {
        case .neuralEngine: device = "ANE"
        case .cpu: device = "CPU"
        case .gpu: device = "GPU"
        default: device = "unknown"
        }
        print("placement", i, layer.name, layer.type, device)
      }
    }
  }
  let model = try await MLModel.load(contentsOf: file, configuration: config)
  if group { try grouped(model) } else { pairs.append(try Pair(i, model)) }
  fflush(stdout)
}
if !group { try run(pairs) }
