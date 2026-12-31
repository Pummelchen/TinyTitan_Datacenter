#include "TTDDMemoryBandwidth.h"

#include <CoreFoundation/CoreFoundation.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef const void *IOReportSubscriptionRef;

extern CFDictionaryRef IOReportCopyAllChannels(uint64_t a, uint64_t b);
extern IOReportSubscriptionRef IOReportCreateSubscription(
    void *a, CFMutableDictionaryRef b, CFMutableDictionaryRef *c, uint64_t d, CFTypeRef e);
extern CFDictionaryRef IOReportCreateSamples(
    IOReportSubscriptionRef a, CFMutableDictionaryRef b, CFTypeRef c);
extern CFDictionaryRef IOReportCreateSamplesDelta(
    CFDictionaryRef a, CFDictionaryRef b, CFTypeRef c);
extern CFStringRef IOReportChannelGetGroup(CFDictionaryRef);
extern CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);

struct TTDDBandwidthSampler {
    IOReportSubscriptionRef subscription;
    CFMutableDictionaryRef channels;
    CFDictionaryRef previous_sample;
    uint64_t previous_ns;
};

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool cf_string_equals(CFStringRef string, const char *value) {
    char buffer[256];
    if (string == NULL || value == NULL) {
        return false;
    }
    if (!CFStringGetCString(string, buffer, (CFIndex)sizeof(buffer), kCFStringEncodingUTF8)) {
        return false;
    }
    return strcmp(buffer, value) == 0;
}

static bool is_dcs_channel(CFDictionaryRef item) {
    return cf_string_equals(IOReportChannelGetGroup(item), "AMC Stats")
        && cf_string_equals(IOReportChannelGetSubGroup(item), "Perf Counters")
        && (cf_string_equals(IOReportChannelGetChannelName(item), "DCS RD")
            || cf_string_equals(IOReportChannelGetChannelName(item), "DCS WR"));
}

static bool select_memory_channels(CFMutableDictionaryRef channels) {
    CFArrayRef all = (CFArrayRef)CFDictionaryGetValue(
        channels, CFSTR("IOReportChannels"));
    if (all == NULL || CFGetTypeID(all) != CFArrayGetTypeID()) {
        return false;
    }
    CFMutableArrayRef selected = CFArrayCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeArrayCallBacks);
    if (selected == NULL) {
        return false;
    }
    CFIndex count = CFArrayGetCount(all);
    for (CFIndex i = 0; i < count; i++) {
        CFDictionaryRef item = (CFDictionaryRef)CFArrayGetValueAtIndex(all, i);
        if (is_dcs_channel(item)) {
            CFArrayAppendValue(selected, item);
        }
    }
    if (CFArrayGetCount(selected) == 0) {
        CFRelease(selected);
        return false;
    }
    CFDictionarySetValue(channels, CFSTR("IOReportChannels"), selected);
    CFRelease(selected);
    return true;
}

TTDDBandwidthSampler *ttdd_bandwidth_sampler_create(void) {
    CFDictionaryRef all = IOReportCopyAllChannels(0, 0);
    if (all == NULL) {
        return NULL;
    }
    CFMutableDictionaryRef channels = CFDictionaryCreateMutableCopy(
        kCFAllocatorDefault, 0, all);
    CFRelease(all);
    if (channels == NULL || !select_memory_channels(channels)) {
        if (channels != NULL) {
            CFRelease(channels);
        }
        return NULL;
    }
    CFMutableDictionaryRef subscribed = NULL;
    IOReportSubscriptionRef subscription = IOReportCreateSubscription(
        NULL, channels, &subscribed, 0, NULL);
    CFRelease(channels);
    if (subscription == NULL || subscribed == NULL) {
        if (subscription != NULL) {
            CFRelease(subscription);
        }
        if (subscribed != NULL) {
            CFRelease(subscribed);
        }
        return NULL;
    }
    CFDictionaryRef sample = IOReportCreateSamples(subscription, subscribed, NULL);
    if (sample == NULL) {
        CFRelease(subscribed);
        CFRelease(subscription);
        return NULL;
    }
    TTDDBandwidthSampler *sampler = calloc(1, sizeof(*sampler));
    if (sampler == NULL) {
        CFRelease(sample);
        CFRelease(subscribed);
        CFRelease(subscription);
        return NULL;
    }
    sampler->subscription = subscription;
    sampler->channels = subscribed;
    sampler->previous_sample = sample;
    sampler->previous_ns = monotonic_ns();
    return sampler;
}

double ttdd_bandwidth_sampler_sample_gb_s(TTDDBandwidthSampler *sampler) {
    if (sampler == NULL || sampler->subscription == NULL
        || sampler->channels == NULL || sampler->previous_sample == NULL) {
        return -1.0;
    }
    uint64_t now = monotonic_ns();
    CFDictionaryRef current = IOReportCreateSamples(
        sampler->subscription, sampler->channels, NULL);
    if (current == NULL) {
        return -1.0;
    }
    CFDictionaryRef delta = IOReportCreateSamplesDelta(
        sampler->previous_sample, current, NULL);
    CFRelease(sampler->previous_sample);
    sampler->previous_sample = current;
    uint64_t elapsed = now > sampler->previous_ns ? now - sampler->previous_ns : 0;
    sampler->previous_ns = now;
    if (delta == NULL) {
        return -1.0;
    }
    CFArrayRef channels = (CFArrayRef)CFDictionaryGetValue(
        delta, CFSTR("IOReportChannels"));
    int64_t bytes = 0;
    if (channels != NULL && CFGetTypeID(channels) == CFArrayGetTypeID()) {
        CFIndex count = CFArrayGetCount(channels);
        for (CFIndex i = 0; i < count; i++) {
            CFDictionaryRef item = (CFDictionaryRef)CFArrayGetValueAtIndex(channels, i);
            int64_t value = IOReportSimpleGetIntegerValue(item, 0);
            if (value > 0) {
                bytes += value;
            }
        }
    }
    CFRelease(delta);
    if (elapsed == 0) {
        return -1.0;
    }
    return (double)bytes / (double)elapsed;  // bytes/ns == GB/s
}

void ttdd_bandwidth_sampler_destroy(TTDDBandwidthSampler *sampler) {
    if (sampler == NULL) {
        return;
    }
    if (sampler->previous_sample != NULL) {
        CFRelease(sampler->previous_sample);
    }
    if (sampler->channels != NULL) {
        CFRelease(sampler->channels);
    }
    if (sampler->subscription != NULL) {
        CFRelease(sampler->subscription);
    }
    free(sampler);
}
