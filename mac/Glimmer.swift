import AppKit
import ServiceManagement

private struct TokenLimits: Codable {
    var output = 16384
    var total = 65536
    var valid: Bool { output > 0 && output <= total && total <= 65536 }
    static let file = URL.homeDirectory.appending(path: "Library/Application Support/Glimmer/limits.json")

    static func load() -> Self {
        guard let data = try? Data(contentsOf: file),
              let limits = try? JSONDecoder().decode(Self.self, from: data), limits.valid else { return Self() }
        return limits
    }

    func save() throws {
        try FileManager.default.createDirectory(at: Self.file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: Self.file, options: .atomic)
    }
}

private enum IdleTimeout {
    static let choices = [1, 5, 15, 30, 60, 0]
    static let file = TokenLimits.file.deletingLastPathComponent().appending(path: "idle.json")

    static var minutes: Int {
        guard let data = try? Data(contentsOf: file),
              let value = try? JSONDecoder().decode(Int.self, from: data), choices.contains(value) else { return 15 }
        return value
    }

    static func label(_ minutes: Int) -> String {
        switch minutes {
        case 0: return "Never"
        case 1: return "1 minute"
        case 60: return "1 hour"
        default: return "\(minutes) minutes"
        }
    }
}

@MainActor
private final class TokenEditor: NSObject, NSTextFieldDelegate {
    private let alert = NSAlert()
    private let output = NSTextField(), total = NSTextField()
    private var limits: TokenLimits {
        TokenLimits(output: Int(output.stringValue) ?? 0, total: Int(total.stringValue) ?? 0)
    }

    private func fill(_ values: TokenLimits) {
        output.stringValue = String(values.output)
        total.stringValue = String(values.total)
        alert.buttons[0].isEnabled = true
    }

    @objc private func useDefaults() {
        alert.window.makeFirstResponder(nil)
        fill(TokenLimits())
    }

    func controlTextDidChange(_ notification: Notification) {
        alert.buttons[0].isEnabled = limits.valid
    }

    func run() {
        alert.messageText = "Token Limits"
        alert.informativeText = "Output includes reasoning. The total must cover the prompt, tools and output. Enter whole numbers from 1 to 65,536."
        alert.addButton(withTitle: "Save")
        alert.addButton(withTitle: "Cancel")
        let reset = NSButton(title: "Use Defaults", target: self, action: #selector(useDefaults))
        let grid = NSGridView(views: [[NSTextField(labelWithString: "Max output tokens"), output],
                                     [NSTextField(labelWithString: "Total token budget"), total],
                                     [NSGridCell.emptyContentView, reset]])
        grid.column(at: 1).width = 120
        grid.setFrameSize(grid.fittingSize)
        alert.accessoryView = grid
        alert.window.initialFirstResponder = output
        output.delegate = self
        total.delegate = self
        fill(TokenLimits.load())
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn, limits.valid else { return }
        do { try limits.save() }
        catch { NSAlert(error: error).runModal() }
    }
}

@main @MainActor
final class GlimmerBar: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private let appName = Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as! String
    private let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as! String
    private var process: Process?
    private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    private let modes = ["System", "Light", "Dark"]
    private var appearance: Int { UserDefaults.standard.integer(forKey: "appearance") }
    private var modelFolder: URL? { UserDefaults.standard.url(forKey: "modelFolder") }
    private let log = URL.homeDirectory.appending(path: "Library/Logs/Glimmer/server.log")
    private let summary = NSMenuItem()
    private let promptRate = NSMenuItem(), generationRate = NSMenuItem()
    private let cacheRow = NSMenuItem(), energyRow = NSMenuItem()
    private var energy: GPUEnergy?
    private let steering = Steering(folder: TokenLimits.file.deletingLastPathComponent())
    private var measureEnergy: Bool { UserDefaults.standard.bool(forKey: "measureEnergy") }
    private var status = "Stopped" {
        didSet { summary.title = "\(appName) \(version) · \(status)" }
    }
    private var detail = "" {
        didSet { summary.subtitle = detail.isEmpty ? nil : detail }
    }
    private var running: Bool { process != nil }
    private var action: String { status == "Downloading" ? "Cancel Download" : running ? "Stop Server" : "Start Server" }

    static func main() {
        let app = NSApplication.shared
        let delegate = GlimmerBar()
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        item.button?.image = NSImage(systemSymbolName: "sparkles", accessibilityDescription: appName)
        item.button?.toolTip = appName
        let menu = NSMenu()
        item.menu = menu
        menu.delegate = self
        func add(_ title: String, _ selector: Selector, subtitle: String? = nil) {
            let entry = menu.addItem(withTitle: title, action: selector, keyEquivalent: "")
            entry.target = self
            entry.subtitle = subtitle
        }
        summary.isEnabled = false
        menu.addItem(summary)
        menu.addItem(cacheRow)
        menu.addItem(promptRate)
        menu.addItem(generationRate)
        menu.addItem(energyRow)
        energyRow.isHidden = !measureEnergy
        energyRow.toolTip = "Average power and tokens per joule across the whole GPU during generation. Requires at least one second."
        resetRates()
        menu.addItem(.separator())
        add("Copy Base URL", #selector(copySetting), subtitle: "http://127.0.0.1:8000/v1")
        add("Copy Model ID", #selector(copySetting), subtitle: "glimmer-1.5")
        menu.addItem(.separator())
        add(action, #selector(toggle))
        menu.addItem(.separator())
        add("Token Limits…", #selector(editLimits))
        menu.addItem(steering.item)
        let idle = NSMenu()
        for minutes in IdleTimeout.choices {
            let option = idle.addItem(withTitle: IdleTimeout.label(minutes), action: #selector(changeIdle), keyEquivalent: "")
            option.tag = minutes
            option.target = self
        }
        menu.addItem(withTitle: "Unload When Idle", action: nil, keyEquivalent: "").submenu = idle
        let folders = NSMenu()
        folders.autoenablesItems = false
        folders.addItem(withTitle: "Hugging Face Cache", action: #selector(resetFolder), keyEquivalent: "").target = self
        folders.addItem(withTitle: "Choose Folder…", action: #selector(chooseFolder), keyEquivalent: "").target = self
        menu.addItem(withTitle: "Model Folder", action: nil, keyEquivalent: "").submenu = folders
        let choices = NSMenu()
        for (i, mode) in modes.enumerated() {
            let option = choices.addItem(withTitle: mode, action: #selector(changeAppearance), keyEquivalent: "")
            option.target = self
            option.tag = i
        }
        menu.addItem(withTitle: "Appearance", action: nil, keyEquivalent: "").submenu = choices
        add("Launch at Login", #selector(toggleLogin))
        add("View Log", #selector(showLog))
        add("Measure GPU Energy", #selector(toggleEnergy))
        menu.items.last?.keyEquivalentModifierMask = .option
        menu.items.last?.isAlternate = true
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit " + appName, action: #selector(NSApp.terminate(_:)), keyEquivalent: "q").target = NSApp
        applyAppearance()
        start()
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        steering.refresh()
        let limits = TokenLimits.load()
        menu.item(withTitle: "Token Limits…")?.subtitle = "\(limits.output.formatted()) output · \(limits.total.formatted()) total"
        let idle = menu.item(withTitle: "Unload When Idle")
        let minutes = IdleTimeout.minutes
        idle?.subtitle = IdleTimeout.label(minutes)
        for option in idle?.submenu?.items ?? [] {
            option.state = option.tag == minutes ? .on : .off
        }
        menu.item(withTitle: "Measure GPU Energy")?.state = measureEnergy ? .on : .off
        let login = menu.item(withTitle: "Launch at Login")
        let state = SMAppService.mainApp.status
        login?.state = state == .enabled ? .on : .off
        login?.subtitle = state == .requiresApproval ? "Allow in System Settings…" : nil
        menu.items.first { $0.action == #selector(toggle) }?.title = action
        if let folders = menu.item(withTitle: "Model Folder")?.submenu {
            folders.items[0].state = modelFolder == nil ? .on : .off
            folders.items[1].state = modelFolder == nil ? .off : .on
            folders.items[1].subtitle = modelFolder.map { ($0.path as NSString).abbreviatingWithTildeInPath }
            for entry in folders.items { entry.isEnabled = canChangeFolder }
        }
        for option in menu.item(withTitle: "Appearance")?.submenu?.items ?? [] {
            option.state = option.tag == appearance ? .on : .off
        }
    }

    private func readout(_ row: NSMenuItem, _ label: String, _ value: String? = nil) {
        row.title = "\(label) · \(value ?? "—")"
        row.attributedTitle = NSAttributedString(string: row.title, attributes: [
            .font: NSFont.menuFont(ofSize: 0), .foregroundColor: NSColor.secondaryLabelColor
        ])
        row.target = self
        row.action = value == nil ? nil : #selector(copySetting)
    }

    private func resetRates() {
        readout(cacheRow, "Cache")
        readout(promptRate, "Prompt")
        readout(generationRate, "Generation")
        readout(energyRow, "GPU")
        energy = nil
    }

    @objc private func toggleEnergy() {
        UserDefaults.standard.set(!measureEnergy, forKey: "measureEnergy")
        energyRow.isHidden = !measureEnergy
        energy = nil
        readout(energyRow, "GPU")
    }

    @objc private func changeIdle(_ sender: NSMenuItem) {
        do {
            let file = IdleTimeout.file
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONEncoder().encode(sender.tag).write(to: file, options: .atomic)
        } catch { NSAlert(error: error).runModal() }
    }

    @objc private func copySetting(_ sender: NSMenuItem) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(sender.subtitle ?? sender.title, forType: .string)
    }

    private var canChangeFolder: Bool {
        !running || status == "Ready" || status == "Request failed"
    }

    @objc private func editLimits() { TokenEditor().run() }

    @objc private func resetFolder() { setFolder(nil) }

    @objc private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.title = "Model Folder"
        panel.message = "Choose a folder with Glimmer 1.5 and its assistant, or create one for downloads."
        panel.prompt = "Choose"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.directoryURL = modelFolder
        NSApp.activate(ignoringOtherApps: true)
        if panel.runModal() == .OK, let url = panel.url { setFolder(url) }
    }

    private func setFolder(_ url: URL?) {
        guard url?.path != modelFolder?.path else { return }
        // A chat can start while the folder picker is open.
        guard canChangeFolder || status == "Starting" else {
            let alert = NSAlert()
            alert.messageText = appName + " is busy"
            alert.informativeText = "Wait for the current request to finish, then choose the folder again."
            alert.runModal()
            return
        }
        UserDefaults.standard.set(url, forKey: "modelFolder")
        if running || status == "Unavailable" {
            stop()
            start()
        }
    }

    @objc private func toggleLogin() {
        let service = SMAppService.mainApp
        do {
            if service.status == .enabled {
                try service.unregister()
            } else if service.status != .requiresApproval {
                try service.register()
            }
        } catch {
            if service.status != .requiresApproval {
                NSApp.activate(ignoringOtherApps: true)
                NSAlert(error: error).runModal()
                return
            }
        }
        if service.status == .requiresApproval { SMAppService.openSystemSettingsLoginItems() }
    }

    @objc private func changeAppearance(_ sender: NSMenuItem) {
        UserDefaults.standard.set(sender.tag, forKey: "appearance")
        applyAppearance()
    }

    private func applyAppearance() {
        NSApp.appearance = appearance == 0 ? nil : NSAppearance(named: appearance == 1 ? .aqua : .darkAqua)
    }

    func applicationWillTerminate(_ notification: Notification) { stop() }

    @objc private func toggle() { running ? stop() : start() }
    @objc private func showLog() { NSWorkspace.shared.open(log) }

    private func stop() {
        guard let child = process else { return }
        process = nil
        try? (child.standardInput as? Pipe)?.fileHandleForWriting.close()
        status = "Stopped"
        detail = ""
        resetRates()
    }

    private func start() {
        let engine = Bundle.main.resourceURL!.appending(path: "engine")
        let child = Process(), output = Pipe()
        child.executableURL = engine.appending(path: "bin/python3")
        child.arguments = ["-BEsu", engine.appending(path: "serve.py").path, "--app"]
        if let modelFolder { child.arguments?.append(modelFolder.path) }
        child.currentDirectoryURL = engine
        child.environment = ProcessInfo.processInfo.environment.merging(
            ["HF_HUB_DISABLE_TELEMETRY": "1", "PORT": "8000"]
        ) { _, value in value }
        child.standardInput = Pipe()
        child.standardOutput = output
        child.standardError = output
        do {
            try FileManager.default.createDirectory(at: log.deletingLastPathComponent(),
                withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try Data().write(to: log, options: .atomic)
            let file = try FileHandle(forWritingTo: log)
            try child.run()
            process = child
            status = "Starting"
            detail = ""
            Task {
                defer { try? file.close() }
                var failure = "Server exited. Open the log for details."
                do {
                    for try await line in output.fileHandleForReading.bytes.lines {
                        guard process === child else { return }
                        try? file.write(contentsOf: Data((line + "\n").utf8))
                        if line.hasPrefix("Download required ") {
                            askToDownload(child, location: String(line.dropFirst("Download required ".count)))
                        } else if line.hasPrefix("Model folder ") {
                            failure = line + ". Choose another in Model Folder."
                        } else if line.hasPrefix("Downloading file") {
                            failure = "Download failed. Check the log and try again."
                            detail = line
                        } else if line.hasPrefix("Progress ") {
                            detail = String(detail.prefix { $0 != "·" }).trimmingCharacters(in: .whitespaces) + " · " + line.dropFirst(9)
                        } else if line.contains("Address already in use") || line.contains("Errno 48") {
                            failure = "Port 8000 is in use. Stop the other server first."
                        } else if line.contains("LocalEntryNotFoundError") {
                            failure = "Missing files in the model folder."
                            detail = failure
                        } else {
                            update(line)
                        }
                    }
                } catch { failure = error.localizedDescription }
                if process === child {
                    stop()
                    status = "Unavailable"
                    detail = failure
                }
            }
        } catch {
            status = "Unavailable"
            detail = error.localizedDescription
        }
    }

    private func askToDownload(_ child: Process, location: String) {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Download Glimmer 1.5?"
        alert.informativeText = "The model and its assistant use about 16.1 GB in total. Only missing files will be downloaded from Hugging Face.\n\nModel folder\n\(location)"
        alert.addButton(withTitle: "Download")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Choose Folder…")
        while process === child {
            switch alert.runModal() {
            case .alertFirstButtonReturn:
                status = "Downloading"
                detail = "Connecting to Hugging Face…"
                try? (child.standardInput as? Pipe)?.fileHandleForWriting.write(contentsOf: Data("download\n".utf8))
                return
            case .alertThirdButtonReturn:
                chooseFolder()
            default:
                stop()
            }
        }
    }

    private func update(_ line: String) {
        if line.contains("Uvicorn running on") {
            status = "Ready"
            detail = ""
        } else if line.hasPrefix("Loading Glimmer") {
            status = "Loading model"
            detail = ""
        } else if line == "Unloaded idle model" {
            resetRates()
            status = "Ready"
            detail = "Model unloaded · Reloads on next chat"
        } else if line.hasPrefix("Reading prompt") {
            resetRates()
            status = "Reading prompt"
            detail = String(line.dropFirst("Reading prompt (".count).dropLast())
            let counts = line.split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) }
            if counts.count == 2 {
                readout(cacheRow, "Cache", "\(counts[1].formatted()) reused · \((counts[0] - counts[1]).formatted()) new")
            }
        } else if line.hasPrefix("Prompt ") || line.hasPrefix("Generating ") || line.hasPrefix("Generated ") {
            let parts = line.components(separatedBy: " at ")
            let prompt = line.hasPrefix("Prompt ")
            detail = prompt ? parts[0] : String(parts[0].drop(while: { $0 != " " }).dropFirst())
            if parts.count == 2 {
                readout(prompt ? promptRate : generationRate, prompt ? "Prompt" : "Generation", parts[1])
            }
            if line.hasPrefix("Prompt processed") {
                status = "Generating"
                if measureEnergy {
                    energy = GPUEnergy()
                    if energy == nil { readout(energyRow, "GPU", "Unavailable") }
                }
            } else if prompt, parts.count == 2 {
                let counts = parts[0].split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) }
                if counts.count == 2, let rate = Double(parts[1].prefix { $0 != " " }), rate > 0 {
                    let seconds = Int(ceil(Double(counts[1] - counts[0]) / rate))
                    detail += " · ~\(seconds)s left"
                }
            } else if let count = Int(detail.prefix(while: { $0.isNumber })),
                      let report = energy?.report(tokens: count) {
                readout(energyRow, "GPU", report)
            }
            if line.hasPrefix("Generated ") {
                energy = nil
                status = "Ready"
            }
        } else if line == "Stopped during prefill" || line == "Request cancelled" {
            energy = nil
            status = "Ready"
            detail = line
        } else if line.contains("Exception in ASGI") {
            energy = nil
            status = "Request failed"
            detail = "Open the log for details."
        }
    }
}
