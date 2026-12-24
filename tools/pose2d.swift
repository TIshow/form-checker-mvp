// 動画に写っている人の2D姿勢を取り出す。macOS 標準の Vision を使うので、通信も追加の部品も要らない。
//
//   pose2d <動画> <1秒に何枚見るか> <出力.json>
//
// `tools/find_strokes.py` が必要なときに自動でコンパイルして使う。
import AVFoundation
import Foundation
import Vision

let args = CommandLine.arguments
guard args.count == 4, let hz = Double(args[2]), hz > 0 else {
    FileHandle.standardError.write("usage: pose2d <video> <hz> <out.json>\n".data(using: .utf8)!)
    exit(2)
}
let asset = AVURLAsset(url: URL(fileURLWithPath: args[1]))
guard let track = try await asset.loadTracks(withMediaType: .video).first else {
    FileHandle.standardError.write("映像がありません\n".data(using: .utf8)!)
    exit(1)
}
let (size, tf, rate) = try await track.load(.naturalSize, .preferredTransform, .nominalFrameRate)
let step = max(1, Int((Double(rate) / hz).rounded()))

// iPhone の縦撮りは「横向きの画素＋回転の印」で入っている。印のとおりに起こしてから渡す
let turn = (Int((atan2(tf.b, tf.a) * 180 / .pi).rounded()) + 360) % 360
let orient: CGImagePropertyOrientation = [90: .right, 180: .down, 270: .left][turn] ?? .up
let upright = turn % 180 == 90 ? CGSize(width: size.height, height: size.width) : size

let names: [(String, VNHumanBodyPoseObservation.JointName)] = [
    ("nose", .nose), ("neck", .neck), ("l_shoulder", .leftShoulder), ("r_shoulder", .rightShoulder),
    ("l_elbow", .leftElbow), ("r_elbow", .rightElbow), ("l_wrist", .leftWrist), ("r_wrist", .rightWrist),
    ("root", .root), ("l_hip", .leftHip), ("r_hip", .rightHip), ("l_knee", .leftKnee), ("r_knee", .rightKnee),
    ("l_ankle", .leftAnkle), ("r_ankle", .rightAnkle)]

let reader = try AVAssetReader(asset: asset)
let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
reader.add(output)
reader.startReading()

var rows: [Int: [String: Any]] = [:]
let lock = NSLock(), room = DispatchSemaphore(value: 6), group = DispatchGroup()
let queue = DispatchQueue(label: "pose", attributes: .concurrent)
var i = -1
while let sample = output.copyNextSampleBuffer() {
    guard let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
    i += 1
    if i % step != 0 { continue }
    let t = CMSampleBufferGetPresentationTimeStamp(sample).seconds, n = i
    room.wait()
    group.enter()
    queue.async {
        defer { room.signal(); group.leave() }
        autoreleasepool {
            let request = VNDetectHumanBodyPoseRequest()
            try? VNImageRequestHandler(cvPixelBuffer: pixels, orientation: orient).perform([request])
            let people = (request.results ?? []).map { person -> [[Double]] in
                let found = (try? person.recognizedPoints(.all)) ?? [:]
                return names.map { _, key in
                    guard let p = found[key], p.confidence > 0 else { return [0, 0, 0] }
                    return [(p.location.x * upright.width * 10).rounded() / 10,
                            ((1 - p.location.y) * upright.height * 10).rounded() / 10,
                            (Double(p.confidence) * 100).rounded() / 100]
                }
            }
            lock.lock()
            rows[n] = ["t": t, "people": people]
            lock.unlock()
        }
    }
}
group.wait()
guard reader.status == .completed else {
    FileHandle.standardError.write("動画を最後まで読めませんでした: \(String(describing: reader.error))\n".data(using: .utf8)!)
    exit(1)
}
let out: [String: Any] = ["width": upright.width, "height": upright.height, "fps": Double(rate),
                          "joints": names.map(\.0), "frames": rows.keys.sorted().map { rows[$0]! }]
try JSONSerialization.data(withJSONObject: out).write(to: URL(fileURLWithPath: args[3]))
