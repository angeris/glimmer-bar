import Foundation

// Optional, system-wide GPU telemetry. Resolve the private IOReport API only
// when requested. Missing symbols or counters leave inference unaffected.
final class GPUEnergy {
    private typealias CopyChannels = @convention(c) (CFString, CFString?, UInt64, UInt64, UInt64) -> Unmanaged<CFDictionary>?
    private typealias Subscribe = @convention(c) (CFTypeRef?, CFMutableDictionary,
        UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>?, UInt64, CFTypeRef?) -> Unmanaged<CFTypeRef>?
    private typealias Samples = @convention(c) (CFTypeRef, CFMutableDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias Label = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
    private typealias Value = @convention(c) (CFDictionary, Int32) -> Int64
    private static let library = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY)

    private static func bind<T>(_ name: String, as: T.Type) -> T? {
        guard let library, let symbol = dlsym(library, "IOReport" + name) else { return nil }
        return unsafeBitCast(symbol, to: T.self)
    }

    private let subscription: CFTypeRef
    private let channels: CFMutableDictionary
    private let samples: Samples
    private let name: Label
    private let unit: Label
    private let value: Value
    private var initial = 0.0
    private var start = 0.0

    init?() {
        guard let copy = Self.bind("CopyChannelsInGroup", as: CopyChannels.self),
              let subscribe = Self.bind("CreateSubscription", as: Subscribe.self),
              let samples = Self.bind("CreateSamples", as: Samples.self),
              let name = Self.bind("ChannelGetChannelName", as: Label.self),
              let unit = Self.bind("ChannelGetUnitLabel", as: Label.self),
              let value = Self.bind("SimpleGetIntegerValue", as: Value.self),
              let group = copy("Energy Model" as CFString, nil, 0, 0, 0)?.takeRetainedValue(),
              let requested = CFDictionaryCreateMutableCopy(nil, 0, group) else { return nil }
        var active: Unmanaged<CFMutableDictionary>?
        guard let subscription = subscribe(nil, requested, &active, 0, nil)?.takeRetainedValue() else { return nil }
        self.subscription = subscription
        self.channels = active?.takeRetainedValue() ?? requested
        self.samples = samples
        self.name = name
        self.unit = unit
        self.value = value
        guard let first = joules() else { return nil }
        initial = first
        start = ProcessInfo.processInfo.systemUptime
    }

    private func joules() -> Double? {
        guard let snapshot = samples(subscription, channels, nil)?.takeRetainedValue(),
              let rows = (snapshot as NSDictionary)["IOReportChannels"] as? [NSDictionary] else { return nil }
        for row in rows {
            let channel = row as CFDictionary
            guard name(channel)?.takeUnretainedValue() as String? == "GPU Energy" else { continue }
            let reading = Double(value(channel, 0))
            switch unit(channel)?.takeUnretainedValue() as String? {
            case "nJ": return reading * 1e-9
            case "uJ", "µJ": return reading * 1e-6
            case "mJ": return reading * 1e-3
            case "J": return reading
            default: return nil
            }
        }
        return nil
    }

    func report(tokens: Int) -> String? {
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        guard elapsed >= 1, tokens > 1, let current = joules(), current > initial else { return nil }
        let energy = current - initial
        return String(format: "%.1f W · %.2f tok/J", energy / elapsed, Double(tokens - 1) / energy)
    }
}
