import SwiftUI

// Artwork for the macOS app icon.
struct Glint: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        path.move(to: CGPoint(x: 0.5, y: 0))
        for i in 0..<4 {
            let t = CGAffineTransform(translationX: 0.5, y: 0.5).rotated(by: .pi * CGFloat(i) / 2)
            path.addCurve(to: CGPoint(x: 0.5, y: 0).applying(t),
                control1: CGPoint(x: 0.059, y: -0.132).applying(t),
                control2: CGPoint(x: 0.132, y: -0.059).applying(t))
        }
        return path.applying(.init(scaleX: rect.width, y: rect.height))
    }
}

struct Artwork: View {
    var body: some View {
        ZStack {
            let orbit = Ellipse().stroke(
                LinearGradient(colors: [.white.opacity(0.18), .mint, .cyan], startPoint: .top, endPoint: .bottom),
                lineWidth: 2.6
            ).frame(width: 84, height: 29).rotationEffect(.degrees(-32)).frame(width: 100, height: 100)
            orbit.mask(Rectangle().offset(y: -50))
            Glint().fill(LinearGradient(colors: [.white, .white, .mint], startPoint: .topLeading, endPoint: .bottomTrailing))
                .frame(width: 59, height: 73).shadow(color: .cyan.opacity(0.65), radius: 9)
            orbit.mask(Rectangle().offset(y: 50))
            Glint().fill(.white).frame(width: 14, height: 17).offset(x: 23, y: -26)
            Circle().fill(.white).frame(width: 4).offset(x: -26, y: -15)
        }.frame(width: 100, height: 100)
    }
}

@main enum Icon {
    @MainActor static func main() throws {
        let shape = RoundedRectangle(cornerRadius: 23, style: .continuous)
        let image = ZStack {
            shape.fill(LinearGradient(colors: [Color(red: 0.03, green: 0.09, blue: 0.21),
                Color(red: 0.04, green: 0.20, blue: 0.41), Color(red: 0, green: 0.55, blue: 0.62)],
                startPoint: .topLeading, endPoint: .bottomTrailing))
            shape.strokeBorder(.white.opacity(0.27), lineWidth: 0.65)
            Artwork()
        }.frame(width: 100, height: 100).shadow(color: .black.opacity(0.3), radius: 1.8, y: 2)
         .frame(width: 124, height: 124)
        let renderer = ImageRenderer(content: image)
        for size in [16, 32, 128, 256, 512] {
            for scale in [1, 2] {
                renderer.scale = CGFloat(size * scale) / 124
                let name = "icon_\(size)x\(size)" + (scale == 2 ? "@2x" : "") + ".png"
                let data = NSBitmapImageRep(cgImage: renderer.cgImage!).representation(using: .png, properties: [:])!
                try data.write(to: URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent(name))
            }
        }
    }
}
