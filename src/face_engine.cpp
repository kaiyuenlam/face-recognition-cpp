#include "face_engine.hpp"

FaceEngine::FaceEngine(const std::string& detector_model_path,
                       const std::string& recognizer_model_path,
                       const float score_threshold,
                       const float nms_threshold,
                       const int top_k)
{
    detector_ = cv::FaceDetectorYN::create(
        detector_model_path,
        "",
        cv::Size(320, 320), // placeholder; real size is set per frame
        score_threshold,
        nms_threshold,
        top_k
    );
    recognizer_ = cv::FaceRecognizerSF::create(recognizer_model_path, "");
}

std::vector<Detection> FaceEngine::detect(const cv::Mat& frame)
{
    if (frame.size() != last_input_size_) {
        detector_->setInputSize(frame.size());
        last_input_size_ = frame.size();
    }

    cv::Mat faces;
    detector_->detect(frame, faces);

    // Each row of `faces` is 15 floats:
    // x, y, w, h, 5 landmark (x, y) pairs, confidence.
    std::vector<Detection> detections;
    detections.reserve(static_cast<std::size_t>(faces.rows));

    for (int row = 0; row < faces.rows; ++row) {
        const float* face = faces.ptr<float>(row);

        Detection detection;
        detection.box = cv::Rect(cvRound(face[0]), cvRound(face[1]),
                                 cvRound(face[2]), cvRound(face[3]));
        detection.box &= cv::Rect(0, 0, frame.cols, frame.rows);

        for (int i = 0; i < 5; ++i) {
            detection.landmarks[static_cast<std::size_t>(i)] =
                cv::Point(cvRound(face[4 + i * 2]), cvRound(face[5 + i * 2]));
        }

        detection.confidence = face[14];
        detection.raw_row = faces.row(row).clone();

        detections.push_back(std::move(detection));
    }

    return detections;
}

cv::Mat FaceEngine::extractFeature(const cv::Mat& frame, const Detection& detection)
{
    cv::Mat aligned_face;
    recognizer_->alignCrop(frame, detection.raw_row, aligned_face);

    cv::Mat feature;
    recognizer_->feature(aligned_face, feature);

    // feature() returns a view into an internal buffer that is overwritten on
    // the next call, so the caller must own a copy.
    return feature.clone();
}

double FaceEngine::similarity(const cv::Mat& feature_a, const cv::Mat& feature_b) const
{
    return recognizer_->match(feature_a, feature_b, cv::FaceRecognizerSF::FR_COSINE);
}
