import AppKit
import UniformTypeIdentifiers

@MainActor
final class Steering: NSObject, NSMenuItemValidation {
    private let folder: URL
    private let page = URL(string: "https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP")!
    private let filename = "muse-glimmer-15-ref-last-L4-51-a09-v3.gguf"
    private var flag: URL { folder.appending(path: "glp.enabled") }
    private var enabled: Bool { FileManager.default.fileExists(atPath: flag.path) }
    private var preparing = false
    let item = NSMenuItem(title: "GLP Steering", action: nil, keyEquivalent: "")

    init(folder: URL) {
        self.folder = folder
        super.init()
        item.target = self
        item.action = #selector(toggle)
        item.toolTip = "Experimental GLPv3 projection at strength 0.9. Applies to the next request."
        refresh()
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool { !preparing }

    func refresh() {
        item.state = enabled ? .on : .off
        item.subtitle = preparing ? "Preparing vector…" : "Reduces refusals · GLPv3 at 0.9"
    }

    @objc private func toggle() {
        guard !preparing else { return }
        if enabled {
            do { try FileManager.default.removeItem(at: flag) }
            catch { NSAlert(error: error).runModal() }
            refresh()
        } else if FileManager.default.fileExists(atPath: folder.appending(path: filename).path) {
            prepare(folder.appending(path: filename))
        } else {
            prompt("Enable GLP Steering?", message: """
                This optional vector reduces refusals and can change answers. It applies to all clients on the next request.

                Review and accept the Responsible Use Agreement on Hugging Face first. If you’ve accepted it, download the 1.3 MB vector with your local Hugging Face account or choose the GGUF file you downloaded in your browser.
                """)
        }
    }

    private func prompt(_ title: String, message: String) {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "Open Hugging Face")
        alert.addButton(withTitle: "Download & Enable")
        alert.addButton(withTitle: "Choose GGUF…")
        alert.addButton(withTitle: "Cancel").keyEquivalent = "\u{1b}"
        switch alert.runModal() {
        case .alertFirstButtonReturn: NSWorkspace.shared.open(page)
        case .alertSecondButtonReturn: prepare()
        case .alertThirdButtonReturn:
            let panel = NSOpenPanel()
            panel.message = "Choose \(filename) from the linked repository."
            if let type = UTType(filenameExtension: "gguf") { panel.allowedContentTypes = [type] }
            if panel.runModal() == .OK, let file = panel.url { prepare(file) }
        default: break
        }
    }

    private func prepare(_ file: URL? = nil) {
        let engine = Bundle.main.resourceURL!.appending(path: "engine")
        let child = Process()
        child.executableURL = engine.appending(path: "bin/python3")
        child.arguments = ["-BEsu", engine.appending(path: "glp.py").path, folder.path]
        if let file { child.arguments?.append(file.path) }
        child.environment = ProcessInfo.processInfo.environment.merging(["HF_HUB_DISABLE_TELEMETRY": "1"]) { _, v in v }
        child.standardError = FileHandle.nullDevice
        child.terminationHandler = { process in
            let code = process.terminationStatus
            Task { @MainActor in self.finished(code) }
        }
        preparing = true
        refresh()
        do { try child.run() }
        catch {
            preparing = false
            refresh()
            NSAlert(error: error).runModal()
        }
    }

    private func finished(_ code: Int32) {
        preparing = false
        if code == 0 {
            do { try Data().write(to: flag, options: .atomic) }
            catch { NSAlert(error: error).runModal() }
            refresh()
        } else {
            refresh()
            let reason = switch code {
            case 2: "Open Hugging Face, sign in and accept the Responsible Use Agreement. Then download the GGUF in your browser and choose the file, or retry with an authorized local Hugging Face account."
            case 3: "The file doesn’t match the Glimmer 1.5 GLPv3 vector. Choose a fresh copy from Hugging Face."
            default: "Check your connection and folder permissions, or choose the GGUF file downloaded from Hugging Face."
            }
            prompt("GLP Steering is still off", message: reason)
        }
    }
}
