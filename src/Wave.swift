import CoreML
import Foundation

// The Rust worker owns one decoder. Histories stay in Core ML between chunks.
private final class Wave {
  let models: [Int: MLModel]
  let prefix: [String: MLFeatureValue]
  var history: [String: MLFeatureValue]

  init(_ path: String, _ seed: UnsafePointer<Float>, _ count: Int) throws {
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    var net = [Int: MLModel]()
    for n in [2, 4] {
      let url = URL(fileURLWithPath: path).appendingPathComponent("phase\(n).mlmodelc")
      net[n] = try MLModel(contentsOf: url, configuration: config)
    }
    models = net
    var values = [String: MLFeatureValue]()
    var offset = 0
    for i in 0..<18 {
      let key = "past\(i)"
      guard
        let shape = net[2]?.modelDescription.inputDescriptionsByName[key]?.multiArrayConstraint?
          .shape
      else { throw CocoaError(.fileReadCorruptFile) }
      let a = try MLMultiArray(shape: shape, dataType: .float32)
      if count > 0 {
        guard offset + a.count <= count else { throw CocoaError(.fileReadCorruptFile) }
        a.dataPointer.copyMemory(from: seed + offset, byteCount: a.count * 4)
        offset += a.count
      } else {
        a.dataPointer.initializeMemory(as: Float.self, repeating: 0, count: a.count)
      }
      values[key] = MLFeatureValue(multiArray: a)
    }
    guard offset == count else { throw CocoaError(.fileReadCorruptFile) }
    prefix = values
    history = values
  }

  func render(
    _ features: UnsafePointer<Float>, _ frames: Int, _ pcm: UnsafeMutablePointer<Float>,
    _ reset: Bool
  ) throws {
    let n = frames <= 2 ? 2 : 4
    let width = n * 4
    let x = try MLMultiArray(shape: [1, 1024, 1, NSNumber(value: width)], dataType: .float32)
    let dst = x.dataPointer.assumingMemoryBound(to: Float.self)
    if n == frames {
      dst.update(from: features, count: x.count)
    } else {
      // Only a terminal chunk can be short. Discard its padded causal suffix.
      for c in 0..<1024 {
        (dst + c * width).update(from: features + c * frames * 4, count: frames * 4)
        (dst + c * width + frames * 4).update(repeating: 0, count: width - frames * 4)
      }
    }
    var inputs = reset ? prefix : history
    inputs["input"] = MLFeatureValue(multiArray: x)
    let result = try models[n]!.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
    for i in 0..<18 {
      guard let value = result.featureValue(for: "next\(i)") else {
        throw CocoaError(.fileReadCorruptFile)
      }
      history["past\(i)"] = value
    }
    guard let a = result.featureValue(for: "pcm")?.multiArrayValue, a.count == n * 1920,
      a.strides.last?.intValue == 1, a.dataType == .float32
    else { throw CocoaError(.fileReadCorruptFile) }
    pcm.update(from: a.dataPointer.assumingMemoryBound(to: Float.self), count: frames * 1920)
  }
}

@_cdecl("wave_create")
public func createWave(_ root: UnsafePointer<CChar>, _ seed: UnsafePointer<Float>, _ count: Int)
  -> UnsafeMutableRawPointer?
{
  do {
    let wave = try Wave(String(cString: root), seed, count)
    return Unmanaged.passRetained(wave).toOpaque()
  } catch {
    fputs("Core ML init: \(error)\n", stderr)
    return nil
  }
}

@_cdecl("wave_drop")
public func releaseWave(_ ptr: UnsafeMutableRawPointer) {
  Unmanaged<Wave>.fromOpaque(ptr).release()
}

@_cdecl("wave_render")
public func render(
  _ ptr: UnsafeMutableRawPointer, _ features: UnsafePointer<Float>, _ frames: Int,
  _ pcm: UnsafeMutablePointer<Float>, _ reset: Int32
) -> Int32 {
  autoreleasepool {
    do {
      try Unmanaged<Wave>.fromOpaque(ptr).takeUnretainedValue().render(
        features, frames, pcm, reset != 0)
      return 0
    } catch {
      fputs("Core ML prediction: \(error)\n", stderr)
      return -1
    }
  }
}
