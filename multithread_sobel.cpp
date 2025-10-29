/* CPE 442 Lab 4 - Multithreaded Sobel
*/

#include <opencv2/opencv.hpp>
#include <pthread.h>
#include <iostream>
#include <string>
#include <cmath>
#include <chrono>


using namespace cv;

// Integer-scaling clamp
static inline uint8_t clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

// Convert BGR to grayscale using integer weights
Mat to442_grayscale(const Mat& bgr) {
    CV_Assert(bgr.type() == CV_8UC3 || bgr.type() == CV_8UC1);
    if (bgr.type() == CV_8UC1) {
        return bgr.clone();
    }
    
    Mat gray(bgr.rows, bgr.cols, CV_8UC1);
    const int rows = bgr.rows;
    const int cols = bgr.cols;
    
    for (int r = 0; r < rows; ++r) {
        const Vec3b* src = bgr.ptr<Vec3b>(r);
        uint8_t* dst = gray.ptr<uint8_t>(r);
        for (int c = 0; c < cols; ++c) {
            const uint8_t B = src[c][0];
            const uint8_t G = src[c][1];
            const uint8_t R = src[c][2];
            int y = 77 * R + 150 * G + 29 * B;
            dst[c] = static_cast<uint8_t>(y >> 8);
        }
    }
    return gray;
}

// Manual 3x3 Sobel on a grayscale image
Mat to442_sobel(const Mat& gray) {
    CV_Assert(gray.type() == CV_8UC1);
    const int rows = gray.rows;
    const int cols = gray.cols;
    
    Mat output = Mat::zeros(rows, cols, CV_8UC1);
    
    for (int r = 1; r < rows - 1; ++r) {
        const uint8_t* p0 = gray.ptr<uint8_t>(r - 1);
        const uint8_t* p1 = gray.ptr<uint8_t>(r);
        const uint8_t* p2 = gray.ptr<uint8_t>(r + 1);
        uint8_t* out = output.ptr<uint8_t>(r);
        
        for (int c = 1; c < cols - 1; ++c) {
            int a = p0[c - 1], b = p0[c], d = p0[c + 1];
            int e = p1[c - 1], f = p1[c], g = p1[c + 1];
            int h = p2[c - 1], i = p2[c], j = p2[c + 1];
            
            int gx = (-1 * a) + (1 * d) + (-2 * e) + (2 * g) + (-1 * h) + (1 * j);
            int gy = (-1 * a) + (-2 * b) + (-1 * d) + (1 * h) + (2 * i) + (1 * j);
            int mag = std::abs(gx) + std::abs(gy);
            out[c] = clamp_u8(mag);
        }
    }
    return output;
}

// Thread work structure
struct ThreadWork {
    Mat input_region;      // Region of the input frame to process
    Mat output_result;     // Full result after processing
    pthread_mutex_t mutex;
    pthread_cond_t work_ready;
    pthread_cond_t work_done;
    bool has_work;
    bool should_exit;
    bool finished;
};

// Worker thread function - processes gray+Sobel on arbitrary region
void* worker_thread(void* arg) {
    ThreadWork* work = static_cast<ThreadWork*>(arg);
    
    while (true) {
        pthread_mutex_lock(&work->mutex);
        
        // Wait for work
        while (!work->has_work && !work->should_exit) {
            pthread_cond_wait(&work->work_ready, &work->mutex);
        }
        
        if (work->should_exit) {
            pthread_mutex_unlock(&work->mutex);
            break;
        }
        
        pthread_mutex_unlock(&work->mutex);
        
        // Process: grayscale + Sobel
        Mat gray = to442_grayscale(work->input_region);
        Mat sobel = to442_sobel(gray);
        
        // Store the result
        work->output_result = sobel;
        
        // Signal completion
        pthread_mutex_lock(&work->mutex);
        work->has_work = false;
        work->finished = true;
        pthread_cond_signal(&work->work_done);
        pthread_mutex_unlock(&work->mutex);
    }
    
    return nullptr;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <video_file>\n";
        return 1;
    }
    
    const std::string path = argv[1];
    cv::VideoCapture cap(path);
    if (!cap.isOpened()) {
        std::cerr << "Error: could not open video: " << path << "\n";
        return 2;
    }
    
    const bool headless = std::getenv("HEADLESS") != nullptr;
    
    int out_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int out_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0 || std::isnan(fps)) fps = 30.0;
    
    cv::VideoWriter writer;
    if (headless) {
        int fourcc = cv::VideoWriter::fourcc('a','v','c','1');
        if (!writer.open("output.mp4", fourcc, fps, cv::Size(out_w, out_h), true)) {
            fourcc = cv::VideoWriter::fourcc('m','p','4','v');
            if (!writer.open("output.mp4", fourcc, fps, cv::Size(out_w, out_h), true)) {
                fourcc = cv::VideoWriter::fourcc('M','J','P','G');
                if (!writer.open("output.avi", fourcc, fps, cv::Size(out_w, out_h), true)) {
                    std::cerr << "[to442] ERROR: could not open any VideoWriter.\n";
                    return 3;
                }
            }
        }
    } else {
        cv::namedWindow("Sobel Multithreaded", cv::WINDOW_AUTOSIZE);
    }
    
    // Create 4 persistent worker threads
    const int NUM_THREADS = 4;
    pthread_t threads[NUM_THREADS];
    ThreadWork work[NUM_THREADS];
    
    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_mutex_init(&work[i].mutex, nullptr);
        pthread_cond_init(&work[i].work_ready, nullptr);
        pthread_cond_init(&work[i].work_done, nullptr);
        work[i].has_work = false;
        work[i].should_exit = false;
        work[i].finished = false;
        pthread_create(&threads[i], nullptr, worker_thread, &work[i]);
    }
    
    cv::Mat frame;
    Mat result;

    // Start time processing
    auto start_time = std::chrono::high_resolution_clock::now();
    
    while (true) {
        if (!cap.read(frame)) break;
        
        // Initialize result image
        result = Mat::zeros(out_h, out_w, CV_8UC1);
        
        // Calculate quadrant dimensions with 1-pixel overlap to avoid missing edges
        int mid_row = out_h / 2;
        int mid_col = out_w / 2;
        
        // Define overlapping input regions (add 1 pixel border where possible)
        Rect input_regions[4] = {
            Rect(0, 0, mid_col + 1, mid_row + 1),                  // Top-left
            Rect(mid_col - 1, 0, out_w - mid_col + 1, mid_row + 1), // Top-right
            Rect(0, mid_row - 1, mid_col + 1, out_h - mid_row + 1), // Bottom-left
            Rect(mid_col - 1, mid_row - 1, out_w - mid_col + 1, out_h - mid_row + 1) // Bottom-right
        };
        
        // Define where to extract from processed results (accounting for the overlap)
        Rect extract_regions[4] = {
            Rect(0, 0, mid_col, mid_row),              // Top-left: use all
            Rect(1, 0, out_w - mid_col, mid_row),      // Top-right: skip left border
            Rect(0, 1, mid_col, out_h - mid_row),      // Bottom-left: skip top border
            Rect(1, 1, out_w - mid_col, out_h - mid_row) // Bottom-right: skip left & top
        };
        
        // Define where to place in final result
        Rect output_regions[4] = {
            Rect(0, 0, mid_col, mid_row),
            Rect(mid_col, 0, out_w - mid_col, mid_row),
            Rect(0, mid_row, mid_col, out_h - mid_row),
            Rect(mid_col, mid_row, out_w - mid_col, out_h - mid_row)
        };
        
        // Assign work to threads
        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_mutex_lock(&work[i].mutex);
            work[i].input_region = frame(input_regions[i]).clone();
            work[i].has_work = true;
            work[i].finished = false;
            pthread_cond_signal(&work[i].work_ready);
            pthread_mutex_unlock(&work[i].mutex);
        }
        
        // Wait for all threads to complete
        for (int i = 0; i < NUM_THREADS; ++i) {
            pthread_mutex_lock(&work[i].mutex);
            while (!work[i].finished) {
                pthread_cond_wait(&work[i].work_done, &work[i].mutex);
            }
            pthread_mutex_unlock(&work[i].mutex);
        }
        
        // Stitch results together
        for (int i = 0; i < NUM_THREADS; ++i) {
            // Extract the relevant portion (excluding overlap borders) and copy to result
            Mat extracted = work[i].output_result(extract_regions[i]);
            extracted.copyTo(result(output_regions[i]));
        }
        
        // Display or write result
        if (headless) {
            Mat result_bgr;
            cv::cvtColor(result, result_bgr, cv::COLOR_GRAY2BGR);
            writer.write(result_bgr);
        } else {
            cv::imshow("Sobel Multithreaded", result);
            int key = cv::waitKey(1) & 0xFF;
            if (key == 27 || key == 'q') break;
        }
    }

    // Print out processing time
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;
    std::cout << "Total processing time: " << elapsed.count() << " seconds\n";

    
    // Clean up threads
    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_mutex_lock(&work[i].mutex);
        work[i].should_exit = true;
        pthread_cond_signal(&work[i].work_ready);
        pthread_mutex_unlock(&work[i].mutex);
        pthread_join(threads[i], nullptr);
        
        pthread_mutex_destroy(&work[i].mutex);
        pthread_cond_destroy(&work[i].work_ready);
        pthread_cond_destroy(&work[i].work_done);
    }
    
    cap.release();
    if (headless) writer.release();
    else cv::destroyAllWindows();
    
    return 0;
}