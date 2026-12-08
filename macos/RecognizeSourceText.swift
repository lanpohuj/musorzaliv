import Foundation
import Vision

for path in CommandLine.arguments.dropFirst() {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path))
    try handler.perform([request])
    let observations = (request.results ?? []).prefix(32).compactMap { observation in
        observation.topCandidates(1).first.map { ["text": $0.string, "confidence": $0.confidence] as [String: Any] }
    }
    let data = try JSONSerialization.data(withJSONObject: observations)
    print(String(decoding: data, as: UTF8.self))
}
