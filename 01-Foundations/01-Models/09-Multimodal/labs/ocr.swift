// Build with swiftc -O ocr.swift -o /tmp/llmsys-ocr (macOS 15).
import Foundation
import Vision
import ImageIO

// Measure local text recognition only. PNG loading and serialization are excluded.
while let path = readLine() {
    let url = URL(fileURLWithPath: path)
    let source = CGImageSourceCreateWithURL(url as CFURL, nil)!
    let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCacheImmediately:true] as CFDictionary)!
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .fast
    request.usesLanguageCorrection = false
    request.recognitionLanguages = ["en-US"]
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    let start = DispatchTime.now().uptimeNanoseconds
    try handler.perform([request])
    let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
    let texts = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    let data = try JSONSerialization.data(withJSONObject: ["ms":ms,"text":texts])
    print(String(data: data, encoding: .utf8)!)
    fflush(stdout)
}
