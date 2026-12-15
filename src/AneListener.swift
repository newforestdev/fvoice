import CoreML
import Foundation

private final class Encoder {
  var models = [MLModel]()
  var states = [[String: MLFeatureValue]]()
  let input: MLMultiArray
  init(_ path: String, _ seed: UnsafePointer<Float>, _ count: Int) throws {
    input = try MLMultiArray(shape: [1, 1024, 1, 2], dataType: .float32)
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    var offset = 0
    for g in 0..<4 {
      let url = URL(fileURLWithPath: path).appendingPathComponent("stack\(g).mlmodelc")
      let model = try MLModel(contentsOf: url, configuration: config)
      models.append(model)
      var state = [String: MLFeatureValue]()
      let mask = try MLMultiArray(shape: [1, 1, 1, 58], dataType: .float32)
      mask.dataPointer.assumingMemoryBound(to: Float.self).initialize(repeating: 0, count: 58)
      state["mask"] = MLFeatureValue(multiArray: mask)
      for j in 0..<6 {
        for k in 0..<3 {
          let key = "b\(j)_past\(k)"
          guard
            let shape = model.modelDescription.inputDescriptionsByName[key]?.multiArrayConstraint?
              .shape
          else { throw CocoaError(.fileReadCorruptFile) }
          let a = try MLMultiArray(shape: shape, dataType: .float32)
          guard a.count == (k == 2 ? 8192 : 57344), offset + a.count <= count else {
            throw CocoaError(.fileReadCorruptFile)
          }
          a.dataPointer.assumingMemoryBound(to: Float.self).update(
            from: seed + offset, count: a.count)
          offset += a.count
          state[key] = MLFeatureValue(multiArray: a)
        }
      }
      states.append(state)
    }
    guard offset == count else { throw CocoaError(.fileReadCorruptFile) }
  }
  func predict(_ x: UnsafePointer<Float>, _ y: UnsafeMutablePointer<Float>, _ commit: Bool) throws {
    let p = input.dataPointer.assumingMemoryBound(to: Float.self)
    for c in 0..<1024 {
      p[2 * c] = x[c]
      p[2 * c + 1] = x[1024 + c]
    }
    var value = MLFeatureValue(multiArray: input)
    var updated = states
    for g in models.indices {
      var args = states[g]
      args["x"] = value
      let out = try models[g].prediction(from: MLDictionaryFeatureProvider(dictionary: args))
      for j in 0..<6 {
        for k in 0..<3 {
          guard let next = out.featureValue(for: "b\(j)_next\(k)") else {
            throw CocoaError(.fileReadCorruptFile)
          }
          updated[g]["b\(j)_past\(k)"] = next
        }
      }
      guard let result = out.featureValue(for: "y") else { throw CocoaError(.fileReadCorruptFile) }
      value = result
    }
    guard let a = value.multiArrayValue, a.shape == input.shape, a.dataType == .float32 else {
      throw CocoaError(.fileReadCorruptFile)
    }
    let q = a.dataPointer.assumingMemoryBound(to: Float.self)
    let channel = a.strides[1].intValue
    let time = a.strides[3].intValue
    for c in 0..<1024 {
      y[c] = q[c * channel]
      y[c + 1024] = q[c * channel + time]
    }
    if commit { states = updated }
  }
}

@_cdecl("encoder_create")
public func create(_ root: UnsafePointer<CChar>, _ seed: UnsafePointer<Float>, _ count: Int)
  -> UnsafeMutableRawPointer?
{
  autoreleasepool {
    do {
      return Unmanaged.passRetained(try Encoder(String(cString: root), seed, count)).toOpaque()
    } catch {
      fputs("Encoder load failed \(error)\n", stderr)
      return nil
    }
  }
}
@_cdecl("encoder_free")
public func freeEncoder(_ p: UnsafeMutableRawPointer) { Unmanaged<Encoder>.fromOpaque(p).release() }
@_cdecl("encoder_run")
public func run(
  _ p: UnsafeMutableRawPointer, _ x: UnsafePointer<Float>, _ y: UnsafeMutablePointer<Float>,
  _ commit: Int32
) -> Int32 {
  autoreleasepool {
    do {
      try Unmanaged<Encoder>.fromOpaque(p).takeUnretainedValue().predict(x, y, commit != 0)
      return 0
    } catch {
      fputs("Encoder prediction failed \(error)\n", stderr)
      return -1
    }
  }
}
