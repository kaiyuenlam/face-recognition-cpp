#include "gallery.hpp"

#include <filesystem>
#include <utility>

void Gallery::add(std::string name, const cv::Mat& feature)
{
    for (auto& entry : entries_) {
        if (entry.name == name) {
            entry.feature = feature.clone();
            return;
        }
    }
    entries_.push_back({std::move(name), feature.clone()});
}

void Gallery::clear()
{
    entries_.clear();
}

bool Gallery::save(const std::string& path) const
{
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    cv::FileStorage storage(path, cv::FileStorage::WRITE);
    if (!storage.isOpened()) {
        return false;
    }

    storage << "entries" << "[";
    for (const auto& entry : entries_) {
        storage << "{"
                << "name" << entry.name
                << "feature" << entry.feature
                << "}";
    }
    storage << "]";
    return true;
}

bool Gallery::load(const std::string& path)
{
    cv::FileStorage storage(path, cv::FileStorage::READ);
    if (!storage.isOpened()) {
        return false;
    }

    entries_.clear();
    for (const auto& node : storage["entries"]) {
        GalleryEntry entry;
        node["name"] >> entry.name;
        node["feature"] >> entry.feature;
        if (!entry.name.empty() && !entry.feature.empty()) {
            entries_.push_back(std::move(entry));
        }
    }
    return true;
}
