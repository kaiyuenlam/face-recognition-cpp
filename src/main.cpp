#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "face_engine.hpp"
#include "gallery.hpp"

namespace fsys = std::filesystem;

namespace {

// These exact model versions are required for OpenCV 4.6 compatibility;
// the 2023mar YuNet needs OpenCV >= 4.8.
const char* const kDetectorModel = "face_detection_yunet_2022mar.onnx";
const char* const kRecognizerModel = "face_recognition_sface_2021dec.onnx";

const char* const kCliKeys =
    "{help h usage ? |                  | print this help message }"
    "{@input         |                  | optional path to a video file (webcam is used if omitted) }"
    "{camera         | 0                | camera device index }"
    "{models         | models           | directory containing the .onnx models }"
    "{gallery        | data/gallery.yml | file where enrolled identities are stored }"
    "{threshold      | 0.4              | cosine similarity threshold for a positive match }";

// Lets the program find its resources whether it is started from the project
// root or from inside build/.
fsys::path resolvePath(const fsys::path& candidate)
{
    if (candidate.is_relative() && !fsys::exists(candidate) && !fsys::exists(candidate.parent_path())) {
        const fsys::path from_parent = fsys::path("..") / candidate;
        if (fsys::exists(from_parent) || fsys::exists(from_parent.parent_path())) {
            return from_parent;
        }
    }
    return candidate;
}

void drawDetection(cv::Mat& frame,
                   const Detection& detection,
                   const std::string& label,
                   const cv::Scalar& color)
{
    cv::rectangle(frame, detection.box, color, 2);

    for (const cv::Point& landmark : detection.landmarks) {
        cv::circle(frame, landmark, 2, cv::Scalar(255, 0, 0), cv::FILLED);
    }

    const int text_y = detection.box.y > 20 ? detection.box.y - 8 : detection.box.y + 20;
    cv::putText(frame, label, cv::Point(detection.box.x, text_y),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
}

std::string timestampedFilename()
{
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm time_parts{};
    localtime_r(&now, &time_parts);

    char buffer[32];
    std::strftime(buffer, sizeof buffer, "screenshot_%Y%m%d_%H%M%S.png", &time_parts);
    return buffer;
}

} // namespace

int main(int argc, char* argv[])
{
    cv::CommandLineParser parser(argc, argv, kCliKeys);
    parser.about("Real-time face recognition (YuNet + SFace, OpenCV DNN)");
    if (parser.has("help")) {
        parser.printMessage();
        return 0;
    }

    const std::string video_path = parser.get<std::string>("@input");
    const int camera_index = parser.get<int>("camera");
    const double similarity_threshold = parser.get<double>("threshold");
    const fsys::path models_dir = resolvePath(parser.get<std::string>("models"));
    const fsys::path gallery_path = resolvePath(parser.get<std::string>("gallery"));

    if (!parser.check()) {
        parser.printErrors();
        return 1;
    }

    const bool camera_mode = video_path.empty();

    cv::VideoCapture capture;
    if (camera_mode) {
        capture.open(camera_index, cv::CAP_V4L2);
    } else {
        capture.open(video_path);
    }

    if (!capture.isOpened()) {
        std::cerr << "Could not open "
                  << (camera_mode ? "camera " + std::to_string(camera_index)
                                  : "video file '" + video_path + "'")
                  << ".\n";
        return 2;
    }

    if (camera_mode) {
        // MJPG keeps USB webcams at full frame rate; raw YUYV often cannot
        // deliver 640x480 at 30 FPS over USB 2.0.
        capture.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
        capture.set(cv::CAP_PROP_FRAME_WIDTH, 640);
        capture.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
        capture.set(cv::CAP_PROP_FPS, 30);
    }

    const double reported_fps = capture.get(cv::CAP_PROP_FPS);
    const int delay_ms = camera_mode
        ? 1
        : (reported_fps > 0.0
            ? static_cast<int>(std::round(1000.0 / reported_fps))
            : 30);

    std::cout << "Input: "
              << capture.get(cv::CAP_PROP_FRAME_WIDTH) << " x "
              << capture.get(cv::CAP_PROP_FRAME_HEIGHT)
              << " @ " << reported_fps << " FPS (reported)\n";

    std::unique_ptr<FaceEngine> engine;
    try {
        engine = std::make_unique<FaceEngine>(
            (models_dir / kDetectorModel).string(),
            (models_dir / kRecognizerModel).string(),
            0.8F,  // detector confidence threshold
            0.3F,  // non-maximum suppression threshold
            5000   // keep top-K candidates before NMS
        );
    } catch (const cv::Exception& e) {
        std::cerr << "Failed to load models from '" << models_dir.string() << "': "
                  << e.what() << '\n'
                  << "Run scripts/download_models.sh to fetch them.\n";
        return 3;
    }

    Gallery gallery;
    if (fsys::exists(gallery_path) && gallery.load(gallery_path.string())) {
        std::cout << "Loaded " << gallery.size() << " enrolled identity(ies) from "
                  << gallery_path.string() << '\n';
    }

    std::cout << "Controls:\n"
              << "  E       enroll the largest visible face (asks for a name in this terminal)\n"
              << "  C       clear all enrolled identities\n"
              << "  S       save a screenshot\n"
              << "  Q / Esc quit\n";

    const cv::Scalar green(0, 255, 0);
    const cv::Scalar red(0, 0, 255);
    const cv::Scalar gray(200, 200, 200);

    cv::Mat frame;
    cv::TickMeter timer;

    while (true) {
        if (!capture.read(frame) || frame.empty()) {
            std::cout << "End of input.\n";
            break;
        }

        timer.start();

        const std::vector<Detection> detections = engine->detect(frame);

        cv::Mat enrollment_candidate;
        int largest_face_area = 0;

        for (const Detection& detection : detections) {
            const cv::Mat feature = engine->extractFeature(frame, detection);

            std::string label;
            cv::Scalar color;

            if (gallery.empty()) {
                label = cv::format("face %.2f", detection.confidence);
                color = gray;
            } else {
                std::string best_name;
                double best_similarity = -1.0;
                for (const GalleryEntry& entry : gallery.entries()) {
                    const double score = engine->similarity(feature, entry.feature);
                    if (score > best_similarity) {
                        best_similarity = score;
                        best_name = entry.name;
                    }
                }

                if (best_similarity >= similarity_threshold) {
                    label = cv::format("%s (%.3f)", best_name.c_str(), best_similarity);
                    color = green;
                } else {
                    label = cv::format("unknown (%.3f)", best_similarity);
                    color = red;
                }
            }

            drawDetection(frame, detection, label, color);

            if (detection.box.area() > largest_face_area) {
                largest_face_area = detection.box.area();
                enrollment_candidate = feature;
            }
        }

        timer.stop();
        cv::putText(frame, cv::format("FPS: %.1f", timer.getFPS()),
                    cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(0, 255, 255), 2);

        cv::imshow("Real-time Face Recognition", frame);

        const int key = cv::waitKey(delay_ms);

        if (key == 'q' || key == 'Q' || key == 27) {
            break;
        }

        if (key == 'e' || key == 'E') {
            if (enrollment_candidate.empty()) {
                std::cout << "No face visible to enroll.\n";
            } else {
                std::cout << "Enter a name for this face (empty cancels): " << std::flush;
                std::string name;
                std::getline(std::cin, name);

                if (name.empty()) {
                    std::cout << "Enrollment cancelled.\n";
                } else {
                    gallery.add(name, enrollment_candidate);
                    if (gallery.save(gallery_path.string())) {
                        std::cout << "Enrolled '" << name << "' ("
                                  << gallery.size() << " identity(ies) total), saved to "
                                  << gallery_path.string() << '\n';
                    } else {
                        std::cout << "Enrolled '" << name
                                  << "' in memory, but could not write "
                                  << gallery_path.string() << '\n';
                    }
                }
            }
        }

        if (key == 'c' || key == 'C') {
            gallery.clear();
            gallery.save(gallery_path.string());
            std::cout << "Cleared all enrolled identities.\n";
        }

        if (key == 's' || key == 'S') {
            const fsys::path assets_dir = resolvePath("assets");
            fsys::create_directories(assets_dir);
            const fsys::path screenshot_path = assets_dir / timestampedFilename();
            if (cv::imwrite(screenshot_path.string(), frame)) {
                std::cout << "Saved " << screenshot_path.string() << '\n';
            } else {
                std::cout << "Could not save " << screenshot_path.string() << '\n';
            }
        }
    }

    return 0;
}
