import Foundation

/// Short dictations get a second listen from a bigger speech model.
///
/// The small model is fast and steady on long recordings but mishears single words. The bigger
/// model hears words better and punctuates on its own, but on long or silent audio it can invent
/// or drop text. So it is only used for short clips, and only when its text is about as long as
/// what the small model heard.
enum ShortClipSpeech {
    static let modelKey = "ShortClipWhisperModel"
    static let maxSecondsKey = "ShortClipMaxSeconds"
    static let audioWindowFloorKey = "WhisperAudioWindowFloor"

    static var modelName: String? {
        let name = UserDefaults.standard.string(forKey: modelKey) ?? ""
        return name.isEmpty ? nil : name
    }

    static var maxSeconds: Double {
        let value = UserDefaults.standard.double(forKey: maxSecondsKey)
        return value > 0 ? value : 30
    }

    /// Whisper encodes a 30 second window (1500 frames) however short the clip is, and that is
    /// most of its time. A window fitted to the clip is about twice as fast. Below about 800
    /// frames it starts to repeat and mishear words, so the setting is a floor. 0 means the
    /// full window.
    static var audioWindowFloor: Int {
        UserDefaults.standard.integer(forKey: audioWindowFloorKey)
    }

    static func audioWindow(seconds: Double, floor: Int) -> Int32 {
        guard floor > 0 else { return 0 }
        let fitted = Int((seconds * 50).rounded(.up)) + 150
        let window = max(floor, fitted)
        return window >= 1500 ? 0 : Int32(window)
    }

    /// A file with 1.1 s of silence (Whisper skips anything under a second), written once.
    static func warmUpClip() -> URL? {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("slipstream-warm-up.wav")
        if FileManager.default.fileExists(atPath: url.path) { return url }
        let silence = Data(count: PieceCutter.bytesPerSecond * 11 / 10)
        do {
            try PieceCutter.wavFile(pcm: silence).write(to: url)
            return url
        } catch {
            return nil
        }
    }

    /// The second model drops fillers, so its text may be shorter. Much shorter or much longer
    /// means it dropped or invented speech.
    static func accepts(second: String, first: String) -> Bool {
        let firstCount = wordCount(first)
        let secondCount = wordCount(second)
        guard firstCount > 0, secondCount > 0 else { return false }
        let low = Double(firstCount) * 0.6 - 1
        let high = Double(firstCount) * 1.4 + 2
        return Double(secondCount) >= low && Double(secondCount) <= high
    }

    private static func wordCount(_ text: String) -> Int {
        text.split(whereSeparator: { $0.isWhitespace }).count
    }
}
