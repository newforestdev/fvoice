import CoreML
import Foundation

let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let count = Int(try String(contentsOf: dir.appendingPathComponent("count"), encoding: .utf8))!
let cpu = CommandLine.arguments.contains("--cpu")
let config = MLModelConfiguration()
config.computeUnits = cpu ? .cpuOnly : .cpuAndNeuralEngine
let file = dir.appendingPathComponent("block.mlmodelc")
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
      print("placement", layer.name, layer.type, device)
    }
  }
}
let model = try await MLModel.load(contentsOf: file, configuration: config)

func read(_ name: String, _ i: Int) throws -> [Float] {
  let data = try Data(contentsOf: dir.appendingPathComponent("\(name)-\(i).npy"))
  let offset = 10 + Int(data[8]) + 256 * Int(data[9])
  precondition(String(decoding: data[10..<offset], as: UTF8.self).contains("<f4"))
  return data.dropFirst(offset).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

struct ErrorStats {
  var square = 0.0, power = 0.0, peak = 0.0
  mutating func add(_ a: MLMultiArray, _ ref: [Float]) throws {
    let flat = try MLMultiArray(shape: a.shape, dataType: .float32)
    a.transfer(to: flat)
    precondition(flat.count == ref.count)
    let p = flat.dataPointer.assumingMemoryBound(to: Float.self)
    for j in ref.indices {
      let v = Double(ref[j])
      let delta = Double(p[j]) - v
      precondition(delta.isFinite)
      square += delta * delta
      power += v * v
      peak = max(peak, abs(delta))
    }
  }
}

func run(_ m: MLModel) throws {
  let inputs = try (0..<count).map { i in
    try m.modelDescription.inputDescriptionsByName.reduce(into: [String: MLFeatureValue]()) {
      dict, item in
      let a = try MLMultiArray(shape: item.value.multiArrayConstraint!.shape, dataType: .float32)
      let floats = try read(item.key, i)
      precondition(floats.count == a.count)
      floats.withUnsafeBytes {
        a.dataPointer.copyMemory(from: $0.baseAddress!, byteCount: $0.count)
      }
      dict[item.key] = MLFeatureValue(multiArray: a)
    }
  }
  for pass in 0..<6 {
    var previous: MLFeatureProvider?
    var errors = [String: ErrorStats]()
    var times = [Double]()
    for i in inputs.indices {
      try autoreleasepool {
        let t = DispatchTime.now().uptimeNanoseconds
        var values = inputs[i]
        if pass > 0, let prev = previous {
          for j in 0..<3 { values["past\(j)"] = prev.featureValue(for: "next\(j)")! }
        }
        let output = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: values))
        previous = output
        times.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)
        if pass < 2 {
          for key in ["y", "next0", "next1", "next2"] {
            try errors[key, default: ErrorStats()].add(
              output.featureValue(for: key)!.multiArrayValue!, read(key, i))
          }
        }
      }
    }
    for key in errors.keys.sorted() {
      let e = errors[key]!
      print(
        pass == 0 ? "single" : "stream", key, "relative_L2", sqrt(e.square / e.power), "peak",
        e.peak)
    }
    if pass >= 2 { for ms in times { print("coreml,block,\(ms)") } }
  }
}
try run(model)
