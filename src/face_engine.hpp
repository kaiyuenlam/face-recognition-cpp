#pragma once

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/objdetect.hpp>

// One detected face: bounding box, the 5 landmarks (eyes, nose tip, mouth
// corners) and the detector confidence. `raw_row` keeps the original detector
// output row because FaceRecognizerSF::alignCrop needs it in that format.
struct Detection {
    cv::Rect box;
    std::array<cv::Point, 5> landmarks;
    float confidence = 0.0F;
    cv::Mat raw_row;
};

// Wraps the two OpenCV DNN models behind one small interface:
// YuNet for detection and SFace for recognition embeddings.
class FaceEngine {
public:
    // Throws cv::Exception if a model file is missing or incompatible.
    FaceEngine(const std::string& detector_model_path,
               const std::string& recognizer_model_path,
               float score_threshold,
               float nms_threshold,
               int top_k);

    std::vector<Detection> detect(const cv::Mat& frame);

    // Aligns the face using its landmarks, then computes the 128-dimensional
    // SFace embedding used for identity comparison.
    cv::Mat extractFeature(const cv::Mat& frame, const Detection& detection);

    // Cosine similarity between two embeddings. Higher means more similar;
    // ~0.4 is a reasonable decision threshold for SFace.
    double similarity(const cv::Mat& feature_a, const cv::Mat& feature_b) const;

private:
    cv::Ptr<cv::FaceDetectorYN> detector_;
    cv::Ptr<cv::FaceRecognizerSF> recognizer_;
    cv::Size last_input_size_{0, 0};
};
