import CoreML
import Foundation

let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let config = MLModelConfiguration()
config.computeUnits = .cpuAndNeuralEngine
let names = CommandLine.arguments.count > 2
  ? Array(CommandLine.arguments.dropFirst(2)) : (0..<4).map { "stack\($0)" }
for name in names {
  let file = dir.appendingPathComponent("\(name).mlmodelc")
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
      print("placement", name, layer.name, layer.type, device)
    }
  }
}
