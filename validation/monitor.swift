// Build once with swiftc -O validation/monitor.swift -o target/monitor.
// Usage: target/monitor samples.csv ./target/release/speech bench ...
import Foundation
import IOKit

func counter<T>(_ name: String, _ initial: T) -> T? {
    var value = initial
    var length = MemoryLayout<T>.size
    let status = withUnsafeMutablePointer(to: &value) {
        sysctlbyname(name, $0, &length, nil, 0)
    }
    return status == 0 && length == MemoryLayout<T>.size ? value : nil
}

let host = mach_host_self()
func memory() -> vm_statistics64_data_t? {
    var stats = vm_statistics64_data_t()
    var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: stats) / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &stats) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            host_statistics64(host, HOST_VM_INFO64, $0, &count)
        }
    }
    return status == KERN_SUCCESS ? stats : nil
}

let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("usage: monitor samples.csv executable [arguments...]\n", stderr)
    exit(2)
}
let gpu = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
defer { if gpu != 0 { IOObjectRelease(gpu) } }
func utilisation() -> Int? {
    guard gpu != 0,
          let stats = IORegistryEntryCreateCFProperty(gpu, "PerformanceStatistics" as CFString,
              kCFAllocatorDefault, 0)?.takeRetainedValue() as? [String: Any] else { return nil }
    return stats["Device Utilization %"] as? Int
}
let url = URL(fileURLWithPath: args[1])
guard !FileManager.default.fileExists(atPath: url.path),
      FileManager.default.isExecutableFile(atPath: args[2]) else {
    fputs("Specify a new CSV file and an executable path.\n", stderr)
    exit(2)
}
try Data("unix_s,gpu_percent,thermal_state,pressure_level,compressor_bytes,compressions_pages,decompressions_pages,swap_used_bytes,swapins_pages,swapouts_pages\n".utf8).write(to: url, options: .withoutOverwriting)
let output = try FileHandle(forWritingTo: url)
try output.seekToEnd()
func field<T>(_ value: T?) -> String { value.map { String(describing: $0) } ?? "" }
func sample() throws {
    let stats = memory()
    let swap = counter("vm.swapusage", xsw_usage())
    let row = [String(format: "%.3f", Date().timeIntervalSince1970), field(utilisation()),
        field(ProcessInfo.processInfo.thermalState.rawValue),
        field(counter("kern.memorystatus_vm_pressure_level", Int32(0))),
        field(stats.map { UInt64($0.compressor_page_count) * UInt64(vm_kernel_page_size) }),
        field(stats?.compressions), field(stats?.decompressions), field(swap?.xsu_used),
        field(stats?.swapins), field(stats?.swapouts)]
    try output.write(contentsOf: Data((row.joined(separator: ",") + "\n").utf8))
}
let command = Process()
command.executableURL = URL(fileURLWithPath: args[2])
command.arguments = Array(args.dropFirst(3))
try sample()
try command.run()
while command.isRunning {
    Thread.sleep(forTimeInterval: 1)
    try sample()
}
command.waitUntilExit()
try output.close()
if command.terminationReason == .uncaughtSignal { exit(128 + command.terminationStatus) }
exit(command.terminationStatus)
