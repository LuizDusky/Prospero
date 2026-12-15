import AppKit
import SwiftUI
import UniformTypeIdentifiers

private enum VirtualRefreshRate: Int {
    case hz60 = 60
    case hz120 = 120

    static let standard = Self.hz60
}

struct LibraryGame: Codable, Identifiable, Hashable {
    let path: String
    let title: String
    var patch: String?
    var id: String { path }

    init(url: URL) {
        let folder = url.lastPathComponent == "eboot.bin" ? url.deletingLastPathComponent() : url
        path = folder.standardizedFileURL.path
        let manifest = folder.appendingPathComponent("sce_sys/param.json")
        if let data = try? Data(contentsOf: manifest),
           let fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
           let localization = fields["localizedParameters"] as? [String: Any],
           let locale = localization["defaultLanguage"] as? String,
           let entry = localization[locale] as? [String: Any],
           let name = entry["titleName"] as? String, !name.isEmpty {
            title = name
        } else {
            title = folder.deletingPathExtension().lastPathComponent
        }
    }

    var isPackage: Bool {
        ["pkg", "fpkg"].contains(URL(fileURLWithPath: path).pathExtension.lowercased())
    }
    var backgroundArtwork: NSImage? {
        NSImage(contentsOfFile: URL(fileURLWithPath: path).appendingPathComponent("sce_sys/pic0.png").path) ?? artwork
    }
    var artwork: NSImage? {
        NSImage(contentsOfFile: URL(fileURLWithPath: path).appendingPathComponent("sce_sys/icon0.png").path)
    }
}

@MainActor
final class Library: ObservableObject {
    @Published var games: [LibraryGame] = []
    @Published var selection: String?
    @Published var running: String?
    @Published var error: String?
    private var emulatorProcess: Process?

    init() {
        UserDefaults.standard.register(defaults: [
            "tessellation": true,
            "window1080": true,
            "virtualRefreshRate": VirtualRefreshRate.standard.rawValue,
            "checkUpdatesOnLaunch": true, "updateChannel": "preview",
            "disableRayTracing": true, "persistentShaderCache": true,
            "asyncShaderCache": true, "outputWidth": 1920
        ])
        if let data = UserDefaults.standard.data(forKey: "games"),
           let decoded = try? JSONDecoder().decode([LibraryGame].self, from: data) {
            games = decoded
            selection = UserDefaults.standard.string(forKey: "lastGame").flatMap { id in decoded.contains { $0.id == id } ? id : nil } ?? decoded.first?.id
        }
    }

    func showAddGames() {
        let panel = NSOpenPanel()
        panel.message = "Choose a game folder, eboot.bin, or a supported game package."
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK { addGames(panel.urls) }
    }

    func addGames(_ urls: [URL]) {
        var rejected: [String] = []
        var firstAdded: String?
        for url in urls {
            let game = LibraryGame(url: url)
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: game.path, isDirectory: &isDirectory),
                  (game.isPackage && !isDirectory.boolValue) || (isDirectory.boolValue &&
                      FileManager.default.fileExists(atPath: game.path + "/eboot.bin")) else {
                rejected.append(url.lastPathComponent)
                continue
            }
            if !games.contains(where: { $0.id == game.id }) { games.append(game) }
            if firstAdded == nil { firstAdded = game.id }
        }
        if let firstAdded { selection = firstAdded }
        save()
        if !rejected.isEmpty {
            error = "Choose a .pkg or .fpkg file or a game folder containing eboot.bin. Could not add "
                + rejected.joined(separator: ", ") + "."
        }
    }

    func choosePatch(for game: LibraryGame) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        setPatch(url.path, for: game)
    }

    func setPatch(_ path: String?, for game: LibraryGame) {
        guard let index = games.firstIndex(where: { $0.id == game.id }) else { return }
        games[index].patch = path
        save()
    }

    func remove(_ game: LibraryGame) {
        games.removeAll { $0.id == game.id }
        save()
    }

    private func save() {
        games.sort { $0.title.localizedStandardCompare($1.title) == .orderedAscending }
        if let data = try? JSONEncoder().encode(games) {
            UserDefaults.standard.set(data, forKey: "games")
        }
    }

    func launch(_ game: LibraryGame) {
        guard emulatorProcess == nil else { return }
        guard FileManager.default.fileExists(atPath: game.path) else {
            error = "The game is unavailable. Connect its drive and try again."
            return
        }
        let defaults = UserDefaults.standard
        let core = defaults.string(forKey: "core") ?? ""
        let reader = defaults.string(forKey: "reader") ?? ""
        let refreshRate = VirtualRefreshRate(rawValue: defaults.integer(forKey: "virtualRefreshRate"))
            ?? .standard
        let bundledCore = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/kyty_emulator")
        let bundled = core.isEmpty && FileManager.default.isExecutableFile(atPath: bundledCore.path)
        let corePath = core.isEmpty ? (bundled ? bundledCore.path : Bundle.main.bundleURL.deletingLastPathComponent()
            .appendingPathComponent("kyty_emulator").path) : core
        guard FileManager.default.isExecutableFile(atPath: corePath) else {
            error = "Select the kyty_emulator executable in Prospero Settings."
            return
        }
        let executable = URL(fileURLWithPath: corePath)
        let resolvedReader = game.isPackage && !reader.isEmpty ? reader : nil
        if let resolvedReader, !FileManager.default.isExecutableFile(atPath: resolvedReader) {
            error = "Select a compatible package reader in Prospero Settings."
            return
        }
        if let patch = game.patch, !FileManager.default.isReadableFile(atPath: patch) {
            error = "The selected game patch is unavailable."
            return
        }
        let process = Process()
        process.executableURL = executable
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Prospero", isDirectory: true)
        let workingDirectory = bundled ? support.appendingPathComponent("Runtime", isDirectory: true) : executable.deletingLastPathComponent()
        do { try FileManager.default.createDirectory(at: workingDirectory, withIntermediateDirectories: true) }
        catch { self.error = error.localizedDescription; return }
        process.currentDirectoryURL = workingDirectory
        var environment = ProcessInfo.processInfo.environment
        environment["KYTY_BACKEND"] = "metal"
        environment["KYTY_MSL_ONLY"] = "1"
        environment["KYTY_MSL_GDS"] = "1"
        environment["KYTY_VIDEO_OUT_1080P"] = defaults.bool(forKey: "window1080") ? "1" : nil
        environment["KYTY_FPKG_READER"] = resolvedReader
        environment["KYTY_METAL_DISABLE_RAYTRACING"] = defaults.bool(forKey: "disableRayTracing") ? "1" : nil
        if defaults.bool(forKey: "persistentShaderCache") {
            let cache = workingDirectory.appendingPathComponent("MetalCache", isDirectory: true)
            environment["KYTY_METAL_NATIVE_CACHE_DIR"] = cache.path
            environment["KYTY_METAL_CACHE_DIR"] = cache.path
            environment["KYTY_METAL_NATIVE_CACHE_BUILD"] = defaults.bool(forKey: "asyncShaderCache") ? "async" : nil
        } else {
            environment.removeValue(forKey: "KYTY_METAL_NATIVE_CACHE_DIR")
            environment.removeValue(forKey: "KYTY_METAL_CACHE_DIR")
            environment.removeValue(forKey: "KYTY_METAL_NATIVE_CACHE_BUILD")
        }
        environment.removeValue(forKey: "KYTY_AUTO_INPUT")
        environment.removeValue(forKey: "KYTY_AUTO_INPUT_FILE")
        process.environment = environment
        let width = [1280, 1920, 2560, 3840].contains(defaults.integer(forKey: "outputWidth")) ? defaults.integer(forKey: "outputWidth") : 1920
        var arguments = ["--game", game.path, "--screen-width", String(width), "--screen-height", String(width * 9 / 16),
                         "--vblank-frequency", String(refreshRate.rawValue)]
        if defaults.bool(forKey: "tessellation") { arguments += ["--tessellation"] }
        if let patch = game.patch { arguments += ["--game-patch", patch] }
        process.arguments = arguments
        process.terminationHandler = { [weak self] ended in
            let status = ended.terminationStatus
            let reason = ended.terminationReason
            Task { @MainActor in
                self?.emulatorProcess = nil
                self?.running = nil
                if reason == .exit && status != 0 {
                    self?.error = "The emulator exited with status \(status)."
                }
            }
        }
        do {
            try process.run()
            emulatorProcess = process
            running = game.id
            UserDefaults.standard.set(game.id, forKey: "lastGame")
        } catch {
            self.error = error.localizedDescription
        }
    }
}

// A release check is read-only. Installation is deliberately left to the user
// until Developer ID notarization and a signed update feed are available.
struct ProsperoRelease: Decodable {
    let tag_name: String
    let html_url: URL
    let prerelease: Bool
    let draft: Bool
    let body: String?
}

@MainActor
final class ReleaseChecker: ObservableObject {
    @Published var status = "Not checked yet"
    @Published var available: ProsperoRelease?
    @Published var checking = false
    static var version: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.1.0"
    }
    static func components(_ tag: String) -> [Int]? {
        let raw = tag.hasPrefix("v") ? String(tag.dropFirst()) : tag
        guard let numeric = raw.split(separator: "-", maxSplits: 1).first else { return nil }
        let parts = numeric.split(separator: ".")
        guard parts.count == 3 else { return nil }
        let values = parts.compactMap { Int($0) }
        guard values.count == 3, values.allSatisfy({ $0 >= 0 }) else { return nil }
        return values
    }
    func check() async {
        guard !checking else { return }
        checking = true
        status = "Checking GitHub Releases..."
        available = nil
        defer { checking = false }
        do {
            let url = URL(string: "https://api.github.com/repos/LuizDusky/Prospero/releases?per_page=30")!
            var request = URLRequest(url: url)
            request.timeoutInterval = 15
            request.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
            let (data, response) = try await URLSession.shared.data(for: request)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else {
                status = "Could not check releases. Try again later."; return
            }
            let releases = try JSONDecoder().decode([ProsperoRelease].self, from: data)
            let preview = UserDefaults.standard.string(forKey: "updateChannel") != "stable"
            let installed = Self.components(Self.version) ?? [0, 0, 0]
            let candidates = releases.filter { release in
                guard !release.draft, preview || !release.prerelease,
                      let version = Self.components(release.tag_name),
                      release.html_url.scheme == "https", release.html_url.host == "github.com",
                      release.html_url.path.hasPrefix("/LuizDusky/Prospero/releases/") else { return false }
                return installed.lexicographicallyPrecedes(version)
            }
            available = candidates.max { a, b in
                let av = Self.components(a.tag_name)!, bv = Self.components(b.tag_name)!
                return av == bv ? (a.prerelease && !b.prerelease) : av.lexicographicallyPrecedes(bv)
            }
            status = available.map { "Update available: " + $0.tag_name } ?? "No newer release found."
        } catch { status = "Update check failed: " + error.localizedDescription }
    }
}

struct LibraryView: View {
    @ObservedObject var library: Library
    @ObservedObject var updates: ReleaseChecker
    @State private var showLibrary = false
    @State private var query = ""
    @FocusState private var focusedGame: String?
    private var selected: LibraryGame? { library.games.first { $0.id == library.selection } }
    private var filtered: [LibraryGame] {
        query.isEmpty ? library.games : library.games.filter { $0.title.localizedCaseInsensitiveContains(query) }
    }

    var body: some View {
        ZStack {
            Color(red: 0.06, green: 0.10, blue: 0.17)
            if let art = selected?.backgroundArtwork {
                GeometryReader { proxy in
                    Image(nsImage: art).resizable().scaledToFill()
                        .frame(width: proxy.size.width, height: proxy.size.height).clipped()
                }.id(selected?.id).transition(.opacity).accessibilityHidden(true)
            }
            LinearGradient(colors: [.black.opacity(0.70), .black.opacity(0.25), .black.opacity(0.95)],
                           startPoint: .top, endPoint: .bottom)
            VStack(alignment: .leading, spacing: 18) {
                HStack(spacing: 20) {
                    Text("Prospero").font(.system(size: 23, weight: .semibold))
                    Button("Games") { showLibrary = false }.buttonStyle(.plain)
                        .foregroundStyle(showLibrary ? .secondary : .primary)
                    Button("Library") { showLibrary = true }.buttonStyle(.plain)
                        .foregroundStyle(showLibrary ? .primary : .secondary)
                    Spacer()
                    if updates.available != nil {
                        SettingsLink { Label("Update available", systemImage: "arrow.down.circle") }
                    }
                    Button("Add", systemImage: "plus") { library.showAddGames() }
                    SettingsLink { Label("Settings", systemImage: "gearshape") }
                }.font(.headline)
                if showLibrary {
                    TextField("Search library", text: $query).textFieldStyle(.roundedBorder).frame(maxWidth: 320)
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 16) {
                        ForEach(showLibrary ? filtered : library.games) { game in
                            Button {
                                withAnimation(.easeInOut(duration: 0.25)) { library.selection = game.id }
                            } label: {
                                VStack(alignment: .leading, spacing: 6) {
                                    Group {
                                        if let art = game.artwork {
                                            Image(nsImage: art).resizable().scaledToFill()
                                        } else {
                                            RoundedRectangle(cornerRadius: 12).fill(.white.opacity(0.12))
                                                .overlay(Image(systemName: "gamecontroller.fill").font(.system(size: 34)))
                                        }
                                    }
                                    .frame(width: 112, height: 112).clipped()
                                    .clipShape(RoundedRectangle(cornerRadius: 12))
                                    .overlay(RoundedRectangle(cornerRadius: 12)
                                        .strokeBorder(game.id == library.selection ? .white : .clear, lineWidth: 3))
                                    Text(game.title).font(.caption).lineLimit(1).frame(width: 112, alignment: .leading)
                                }
                            }.buttonStyle(.plain).focusable().focused($focusedGame, equals: game.id)
                                .accessibilityLabel(game.title)
                                .contextMenu { Button("Remove from Library") { library.remove(game) } }
                        }
                        Button { library.showAddGames() } label: {
                            RoundedRectangle(cornerRadius: 12).fill(.white.opacity(0.12))
                                .overlay(Image(systemName: "plus").font(.system(size: 32)))
                                .frame(width: 112, height: 112)
                        }.buttonStyle(.plain).accessibilityLabel("Add games")
                    }.padding(.vertical, 4)
                }
                Spacer(minLength: 8)
                if let game = selected {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("PS5  /  " + (game.isPackage ? "Package" : "Game folder"))
                            .font(.caption.weight(.medium)).foregroundStyle(.white.opacity(0.75))
                        Text(game.title).font(.system(size: 42, weight: .semibold)).lineLimit(2)
                        if let patch = game.patch {
                            Label(URL(fileURLWithPath: patch).lastPathComponent, systemImage: "doc.badge.gearshape")
                                .font(.caption).foregroundStyle(.white.opacity(0.75))
                        }
                        HStack {
                            Button(library.running == game.id ? "Running" : "Play", systemImage: "play.fill") {
                                library.launch(game)
                            }.buttonStyle(.borderedProminent).controlSize(.large).tint(.blue)
                                .disabled(library.running != nil)
                            Menu("Game Options") {
                                Button("Choose Patch...") { library.choosePatch(for: game) }
                                if game.patch != nil { Button("Clear Patch") { library.setPatch(nil, for: game) } }
                                Button("Reveal in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: game.path)]) }
                                Button("Remove from Library") { library.remove(game) }
                            }.fixedSize().controlSize(.large)
                        }
                    }.transition(.opacity)
                } else {
                    ContentUnavailableView("Your library", systemImage: "gamecontroller",
                                           description: Text("Add your own games to get started."))
                }
                HStack {
                    Text("Apple Silicon  /  Metal").font(.caption)
                    Spacer()
                    Text("v" + ReleaseChecker.version).font(.caption)
                }.foregroundStyle(.white.opacity(0.65))
            }.padding(30)
        }.foregroundStyle(.white).frame(minWidth: 760, minHeight: 500)
        .dropDestination(for: URL.self) { urls, _ in library.addGames(urls); return true }
        .onChange(of: focusedGame) { _, value in if let value { library.selection = value } }
        .onChange(of: library.games) { _, games in
            if !games.contains(where: { $0.id == library.selection }) { library.selection = games.first?.id }
        }
        .alert("Prospero", isPresented: Binding(get: { library.error != nil }, set: { if !$0 { library.error = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(library.error ?? "") }
    }
}

struct ProsperoSettings: View {
    @ObservedObject var updates: ReleaseChecker
    @AppStorage("core") private var core = ""
    @AppStorage("reader") private var reader = ""
    @AppStorage("tessellation") private var tessellation = true
    @AppStorage("window1080") private var window1080 = true
    @AppStorage("virtualRefreshRate") private var virtualRefreshRate = VirtualRefreshRate.standard
    @AppStorage("appearance") private var appearance = "system"
    @AppStorage("outputWidth") private var outputWidth = 1920
    @AppStorage("disableRayTracing") private var disableRayTracing = true
    @AppStorage("persistentShaderCache") private var persistentShaderCache = true
    @AppStorage("asyncShaderCache") private var asyncShaderCache = true
    @AppStorage("checkUpdatesOnLaunch") private var checkUpdatesOnLaunch = true
    @AppStorage("updateChannel") private var updateChannel = "preview"

    var body: some View {
        TabView {
            Form {
                Section("Emulator") {
                    FileSetting(title: "Executable", path: $core, defaultLabel: "Bundled or adjacent core")
                    FileSetting(title: "Package reader", path: $reader, defaultLabel: "Built-in reader")
                }
                Section("Interface") {
                    Picker("Appearance", selection: $appearance) {
                        Text("System").tag("system"); Text("Light").tag("light"); Text("Dark").tag("dark")
                    }
                }
            }.formStyle(.grouped).tabItem { Label("General", systemImage: "gearshape") }
            Form {
                Section("Video") {
                    Picker("Window resolution", selection: $outputWidth) {
                        Text("720p").tag(1280); Text("1080p").tag(1920)
                        Text("1440p").tag(2560); Text("4K").tag(3840)
                    }
                    Toggle("Report 1080p to games", isOn: $window1080)
                    Picker("Virtual refresh rate", selection: $virtualRefreshRate) {
                        Text("60 Hz").tag(VirtualRefreshRate.hz60); Text("120 Hz").tag(VirtualRefreshRate.hz120)
                    }
                    Text("Games choose their internal render resolution. Window size is not internal scaling.")
                        .foregroundStyle(.secondary)
                }
                Section("Metal") {
                    Toggle("Enable tessellation", isOn: $tessellation)
                    Toggle("Disable experimental ray tracing", isOn: $disableRayTracing)
                    LabeledContent("MetalFX", value: "Not implemented")
                }
            }.formStyle(.grouped).tabItem { Label("Graphics", systemImage: "display") }
            Form {
                Section("Shader cache") {
                    Toggle("Persistent shader cache", isOn: $persistentShaderCache)
                    Toggle("Asynchronous native cache compilation (developer toolchain)", isOn: $asyncShaderCache).disabled(!persistentShaderCache)
                    Text("Applies to the next game launch. Native binary cache compilation also requires configured Metal compiler and SDK paths; normal playback uses the system Metal compiler.")
                        .foregroundStyle(.secondary)
                }
            }.formStyle(.grouped).tabItem { Label("Performance", systemImage: "gauge.with.dots.needle.67percent") }
            Form {
                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Prospero").font(.largeTitle.bold())
                        Text("Version " + ReleaseChecker.version + " / Apple Silicon").foregroundStyle(.secondary)
                        Text("Experimental PS5 emulation with native Metal.")
                    }
                }
                Section("Software updates") {
                    Toggle("Check for updates on launch", isOn: $checkUpdatesOnLaunch)
                    Picker("Release channel", selection: $updateChannel) {
                        Text("Stable").tag("stable"); Text("Preview").tag("preview")
                    }
                    Button("Check for Updates", systemImage: "arrow.clockwise") { Task { await updates.check() } }
                        .disabled(updates.checking)
                    Text(updates.status).foregroundStyle(.secondary)
                    if let release = updates.available {
                        Link("View update and download", destination: release.html_url)
                    }
                    Text("Automatic installation requires a signed update feed. Games are never interrupted.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section {
                    Link("Release notes", destination: URL(string: "https://github.com/LuizDusky/Prospero/releases")!)
                    Link("Report an issue", destination: URL(string: "https://github.com/LuizDusky/Prospero/issues")!)
                }
            }.formStyle(.grouped).tabItem { Label("About", systemImage: "info.circle") }
        }.frame(minWidth: 560, minHeight: 460)
    }
}

struct FileSetting: View {
    var title: String
    @Binding var path: String
    var defaultLabel = "None"

    var body: some View {
        LabeledContent(title) {
            Text(path.isEmpty ? defaultLabel : URL(fileURLWithPath: path).lastPathComponent)
                .lineLimit(1).help(path)
            Button("Choose…") {
                let panel = NSOpenPanel()
                if panel.runModal() == .OK, let file = panel.url { path = file.path }
            }
            if !path.isEmpty {
                Button("Clear") { path = "" }
                    .accessibilityLabel("Clear \(title)")
            }
        }
    }
}

@MainActor
final class ProsperoAppDelegate: NSObject, NSApplicationDelegate {
    let library = Library()
    let updates = ReleaseChecker()

    func application(_ application: NSApplication, open urls: [URL]) {
        library.addGames(urls)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        if UserDefaults.standard.bool(forKey: "checkUpdatesOnLaunch") { Task { await updates.check() } }
        let arguments = CommandLine.arguments
        guard let play = arguments.firstIndex(of: "--play"), play + 1 < arguments.count else { return }
        let url = URL(fileURLWithPath: arguments[play + 1])
        library.addGames([url])
        let identifier = LibraryGame(url: url).id
        guard var game = library.games.first(where: { $0.id == identifier }) else { return }
        if let patch = arguments.firstIndex(of: "--game-patch"), patch + 1 < arguments.count {
            let patchPath = URL(fileURLWithPath: arguments[patch + 1]).standardizedFileURL.path
            library.setPatch(patchPath, for: game)
            game.patch = patchPath
        }
        library.launch(game)
    }
}

@main
struct ProsperoApp: App {
    @NSApplicationDelegateAdaptor(ProsperoAppDelegate.self) private var delegate
    @AppStorage("appearance") private var appearance = "system"

    var body: some Scene {
        WindowGroup("Prospero") {
            LibraryView(library: delegate.library, updates: delegate.updates)
                .preferredColorScheme(appearance == "light" ? .light : appearance == "dark" ? .dark : nil)
        }
        Settings { ProsperoSettings(updates: delegate.updates) }
    }
}
