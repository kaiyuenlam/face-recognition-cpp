#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct GalleryEntry {
    std::string name;
    cv::Mat feature;
};

// In-memory store of named face embeddings, persisted as a YAML file so
// enrolled identities survive a restart.
class Gallery {
public:
    // Adds a new identity, or replaces the feature if the name already exists.
    void add(std::string name, const cv::Mat& feature);
    void clear();

    bool empty() const { return entries_.empty(); }
    std::size_t size() const { return entries_.size(); }
    const std::vector<GalleryEntry>& entries() const { return entries_; }

    bool save(const std::string& path) const;
    bool load(const std::string& path);

private:
    std::vector<GalleryEntry> entries_;
};
