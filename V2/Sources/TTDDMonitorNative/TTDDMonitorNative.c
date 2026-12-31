#include "TTDDMonitorNative.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <SystemConfiguration/SystemConfiguration.h>
#include <ifaddrs.h>
#include <mach/mach.h>
#include <mach/vm_statistics.h>
#include <net/if.h>
#include <net/if_var.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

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
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);
extern int32_t IOReportStateGetCount(CFDictionaryRef);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef, int32_t);
extern int64_t IOReportStateGetResidency(CFDictionaryRef, int32_t);

typedef struct {
    IOReportSubscriptionRef subscription;
    CFMutableDictionaryRef channels;
    CFDictionaryRef previous_sample;
    uint64_t previous_ns;
    double ecpu_usage_accumulator;
    double pcpu_usage_accumulator;
    double ecpu_frequency_weight;
    double pcpu_frequency_weight;
    uint64_t ecpu_core_count;
    uint64_t pcpu_core_count;
} IOReportSampler;

typedef struct {
    IOReportSampler io_report;
    bool have_disk;
    uint64_t previous_disk_read;
    uint64_t previous_disk_write;
    uint64_t previous_disk_ns;
    bool have_network;
    char tb4_ifnames[2][IFNAMSIZ];
    bool tb4_ifnames_resolved;
    uint64_t last_tb4_probe_ns;
    uint32_t previous_rx[2];
    uint32_t previous_tx[2];
    uint64_t previous_network_ns;
} TTDMonitorNativeSampler;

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

static bool cf_string_has_prefix(CFStringRef string, const char *prefix) {
    char buffer[256];
    if (string == NULL || prefix == NULL) {
        return false;
    }
    if (!CFStringGetCString(string, buffer, (CFIndex)sizeof(buffer), kCFStringEncodingUTF8)) {
        return false;
    }
    return strncmp(buffer, prefix, strlen(prefix)) == 0;
}

static bool cf_string_contains(CFStringRef string, const char *needle) {
    char buffer[256];
    if (string == NULL || needle == NULL) {
        return false;
    }
    if (!CFStringGetCString(string, buffer, (CFIndex)sizeof(buffer), kCFStringEncodingUTF8)) {
        return false;
    }
    return strstr(buffer, needle) != NULL;
}

static double number_as_double(CFTypeRef value) {
    double result = 0.0;
    if (value == NULL || CFGetTypeID(value) != CFNumberGetTypeID()) {
        return 0.0;
    }
    CFNumberGetValue((CFNumberRef)value, kCFNumberDoubleType, &result);
    return result;
}

static double energy_to_watts(int64_t value, CFStringRef unit, double seconds) {
    if (value <= 0 || seconds <= 0.0 || unit == NULL) {
        return 0.0;
    }
    double divider = 0.0;
    if (cf_string_equals(unit, "mJ")) {
        divider = 1000.0;
    } else if (cf_string_equals(unit, "uJ")) {
        divider = 1000000.0;
    } else if (cf_string_equals(unit, "nJ")) {
        divider = 1000000000.0;
    } else if (cf_string_equals(unit, "J")) {
        divider = 1.0;
    }
    if (divider == 0.0) {
        return 0.0;
    }
    return ((double)value / divider) / seconds;
}

static bool select_io_report_channels(CFMutableDictionaryRef channels) {
    CFArrayRef all_channels = (CFArrayRef)CFDictionaryGetValue(channels, CFSTR("IOReportChannels"));
    if (all_channels == NULL || CFGetTypeID(all_channels) != CFArrayGetTypeID()) {
        return false;
    }
    CFIndex count = CFArrayGetCount(all_channels);
    CFMutableArrayRef selected = CFArrayCreateMutable(
        kCFAllocatorDefault, 0, &kCFTypeArrayCallBacks);
    if (selected == NULL) {
        return false;
    }
    for (CFIndex i = 0; i < count; i++) {
        CFDictionaryRef item = (CFDictionaryRef)CFArrayGetValueAtIndex(all_channels, i);
        CFStringRef group = IOReportChannelGetGroup(item);
        CFStringRef subgroup = IOReportChannelGetSubGroup(item);
        CFStringRef channel = IOReportChannelGetChannelName(item);
        bool keep = false;
        if (cf_string_equals(group, "CPU Stats")
            && cf_string_equals(subgroup, "CPU Core Performance States")
            && (cf_string_has_prefix(channel, "ECPU") || cf_string_has_prefix(channel, "PCPU"))) {
            keep = true;
        }
        if (cf_string_equals(group, "Energy Model")
            && (cf_string_equals(channel, "ECPU")
                || cf_string_equals(channel, "PCPU")
                || cf_string_equals(channel, "GPU Energy")
                || cf_string_equals(channel, "ANE"))) {
            keep = true;
        }
        if (cf_string_has_prefix(group, "PMP")
            && cf_string_contains(subgroup, "Floor")
            && cf_string_contains(channel, "ANE")) {
            keep = true;
        }
        if (cf_string_equals(group, "AMC Stats")
            && cf_string_equals(subgroup, "Perf Counters")
            && ((cf_string_has_prefix(channel, "ANE") && !cf_string_contains(channel, "DCS"))
                || cf_string_equals(channel, "DCS RD")
                || cf_string_equals(channel, "DCS WR"))) {
            keep = true;
        }
        if (keep) {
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

static bool create_io_report_sampler(IOReportSampler *sampler) {
    memset(sampler, 0, sizeof(*sampler));
    CFDictionaryRef all_channels = IOReportCopyAllChannels(0, 0);
    if (all_channels == NULL) {
        return false;
    }
    CFMutableDictionaryRef channels = CFDictionaryCreateMutableCopy(
        kCFAllocatorDefault, 0, all_channels);
    CFRelease(all_channels);
    if (channels == NULL) {
        return false;
    }
    if (!select_io_report_channels(channels)) {
        CFRelease(channels);
        return false;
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
        return false;
    }
    sampler->subscription = subscription;
    sampler->channels = subscribed;
    sampler->previous_sample = IOReportCreateSamples(subscription, subscribed, NULL);
    sampler->previous_ns = monotonic_ns();
    if (sampler->previous_sample == NULL) {
        CFRelease(subscribed);
        CFRelease(subscription);
        memset(sampler, 0, sizeof(*sampler));
        return false;
    }
    return true;
}

static void destroy_io_report_sampler(IOReportSampler *sampler) {
    if (sampler->previous_sample != NULL) {
        CFRelease(sampler->previous_sample);
    }
    if (sampler->channels != NULL) {
        CFRelease(sampler->channels);
    }
    if (sampler->subscription != NULL) {
        CFRelease(sampler->subscription);
    }
    memset(sampler, 0, sizeof(*sampler));
}

static double active_ratio(CFDictionaryRef item) {
    int32_t state_count = IOReportStateGetCount(item);
    int64_t active = 0;
    int64_t total = 0;
    for (int32_t i = 0; i < state_count; i++) {
        CFStringRef name = IOReportStateGetNameForIndex(item, i);
        int64_t residency = IOReportStateGetResidency(item, i);
        if (residency <= 0) {
            continue;
        }
        total += residency;
        if (!cf_string_equals(name, "IDLE")
            && !cf_string_equals(name, "DOWN")
            && !cf_string_equals(name, "OFF")) {
            active += residency;
        }
    }
    return total > 0 ? (double)active / (double)total : 0.0;
}

static double ane_floor_active_ratio(CFDictionaryRef item) {
    int32_t state_count = IOReportStateGetCount(item);
    int64_t active = 0;
    int64_t total = 0;
    for (int32_t i = 0; i < state_count; i++) {
        CFStringRef name = IOReportStateGetNameForIndex(item, i);
        int64_t residency = IOReportStateGetResidency(item, i);
        if (residency <= 0) {
            continue;
        }
        total += residency;
        if (!cf_string_equals(name, "OFF")
            && !cf_string_equals(name, "IDLE")
            && !cf_string_equals(name, "DOWN")
            && !cf_string_equals(name, "SLEEP")
            && !cf_string_equals(name, "VMIN")
            && !cf_string_equals(name, "F1")
            && !cf_string_equals(name, "F2")
            && !cf_string_equals(name, "0%")) {
            active += residency;
        }
    }
    return total > 0 ? (double)active / (double)total : -1.0;
}

static void sample_io_report(IOReportSampler *sampler, TTDMonitorNativeSample *sample) {
    uint64_t now = monotonic_ns();
    if (sampler->previous_sample == NULL || now <= sampler->previous_ns) {
        return;
    }
    CFDictionaryRef next = IOReportCreateSamples(
        sampler->subscription, sampler->channels, NULL);
    if (next == NULL) {
        return;
    }
    /* Keep sampler->previous_sample retained until after all delta channels are
     * read so borrowed/shallow CF references inside delta remain valid (NB-140). */
    CFDictionaryRef prev = sampler->previous_sample;
    CFDictionaryRef delta = IOReportCreateSamplesDelta(prev, next, NULL);
    sampler->previous_sample = next;
    double seconds = (double)(now - sampler->previous_ns) / 1000000000.0;
    sampler->previous_ns = now;
    if (delta == NULL) {
        CFRelease(prev);
        return;
    }
    CFArrayRef channels = (CFArrayRef)CFDictionaryGetValue(
        delta, CFSTR("IOReportChannels"));
    if (channels == NULL || CFGetTypeID(channels) != CFArrayGetTypeID()) {
        CFRelease(delta);
        CFRelease(prev);
        return;
    }
    double ecpu_usage = 0.0;
    double pcpu_usage = 0.0;
    uint64_t ecpu_count = 0;
    uint64_t pcpu_count = 0;
    double ane_pmp_ratio = 0.0;
    bool ane_pmp_seen = false;
    double ane_bytes = 0.0;
    bool ane_bytes_seen = false;
    double dcs_bytes = 0.0;
    bool dcs_bytes_seen = false;
    for (CFIndex i = 0; i < CFArrayGetCount(channels); i++) {
        CFDictionaryRef item = (CFDictionaryRef)CFArrayGetValueAtIndex(channels, i);
        CFStringRef group = IOReportChannelGetGroup(item);
        CFStringRef subgroup = IOReportChannelGetSubGroup(item);
        CFStringRef channel = IOReportChannelGetChannelName(item);
        if (cf_string_equals(group, "CPU Stats")
            && cf_string_equals(subgroup, "CPU Core Performance States")) {
            double ratio = active_ratio(item);
            if (cf_string_has_prefix(channel, "PCPU")) {
                pcpu_usage += ratio;
                pcpu_count++;
            } else if (cf_string_has_prefix(channel, "ECPU")) {
                ecpu_usage += ratio;
                ecpu_count++;
            }
        } else if (cf_string_has_prefix(group, "PMP")
            && cf_string_contains(subgroup, "Floor")
            && cf_string_contains(channel, "ANE")) {
            double ratio = ane_floor_active_ratio(item);
            if (ratio >= 0.0) {
                ane_pmp_seen = true;
                if (ratio > ane_pmp_ratio) {
                    ane_pmp_ratio = ratio;
                }
            }
        } else if (cf_string_equals(group, "AMC Stats")
            && cf_string_equals(subgroup, "Perf Counters")
            && cf_string_has_prefix(channel, "ANE")
            && !cf_string_contains(channel, "DCS")) {
            ane_bytes_seen = true;
            int64_t bytes = IOReportSimpleGetIntegerValue(item, 0);
            if (bytes > 0) {
                ane_bytes += (double)bytes;
            }
        } else if (cf_string_equals(group, "AMC Stats")
            && cf_string_equals(subgroup, "Perf Counters")
            && (cf_string_equals(channel, "DCS RD")
                || cf_string_equals(channel, "DCS WR"))) {
            dcs_bytes_seen = true;
            int64_t bytes = IOReportSimpleGetIntegerValue(item, 0);
            if (bytes > 0) {
                dcs_bytes += (double)bytes;
            }
        } else if (cf_string_equals(group, "Energy Model")) {
            CFStringRef unit = IOReportChannelGetUnitLabel(item);
            double watts = energy_to_watts(
                IOReportSimpleGetIntegerValue(item, 0), unit, seconds);
            if (cf_string_equals(channel, "ECPU")) {
                sample->ecpu_power_w += watts;
            } else if (cf_string_equals(channel, "PCPU")) {
                sample->pcpu_power_w += watts;
            } else if (cf_string_equals(channel, "GPU Energy")) {
                sample->gpu_power_w += watts;
            } else if (cf_string_equals(channel, "ANE")) {
                sample->ane_power_w += watts;
            }
        }
    }
    if (pcpu_count > 0) {
        sample->pcpu_usage = pcpu_usage / (double)pcpu_count;
    }
    if (ecpu_count > 0) {
        sample->ecpu_usage = ecpu_usage / (double)ecpu_count;
    }
    if (ane_pmp_seen) {
        sample->ane_utilization = ane_pmp_ratio;
        sample->ane_utilization_available = true;
    }
    if (ane_bytes_seen && seconds > 0.0) {
        sample->ane_bandwidth_gb_s = ane_bytes / seconds / 1000000000.0;
        sample->ane_bandwidth_available = true;
    }
    if (dcs_bytes_seen && seconds > 0.0) {
        sample->soc_bandwidth_gb_s = dcs_bytes / seconds / 1000000000.0;
        sample->soc_bandwidth_available = true;
    }
    sample->io_report_available = true;
    CFRelease(delta);
    CFRelease(prev);
}

static double sample_gpu_utilization(void) {
    io_iterator_t iterator = 0;
    CFMutableDictionaryRef matching = IOServiceMatching("IOAccelerator");
    if (matching == NULL
        || IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) != KERN_SUCCESS) {
        return -1.0;
    }
    double maximum = 0.0;
    bool found = false;
    io_service_t service = 0;
    while ((service = IOIteratorNext(iterator)) != 0) {
        CFTypeRef value = IORegistryEntryCreateCFProperty(
            service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (value != NULL && CFGetTypeID(value) == CFDictionaryGetTypeID()) {
            CFTypeRef utilization = CFDictionaryGetValue(
                (CFDictionaryRef)value, CFSTR("Device Utilization %"));
            if (utilization == NULL) {
                utilization = CFDictionaryGetValue(
                    (CFDictionaryRef)value, CFSTR("GPU Activity(%)"));
            }
            if (utilization != NULL && CFGetTypeID(utilization) == CFNumberGetTypeID()) {
                double percent = number_as_double(utilization);
                if (percent > maximum) {
                    maximum = percent;
                }
                found = true;
            }
        }
        if (value != NULL) {
            CFRelease(value);
        }
        IOObjectRelease(service);
    }
    IOObjectRelease(iterator);
    return found ? maximum / 100.0 : -1.0;
}

static bool read_memory(TTDMonitorNativeSample *sample) {
    uint64_t memory = 0;
    size_t memory_size = sizeof(memory);
    if (sysctlbyname("hw.memsize", &memory, &memory_size, NULL, 0) != 0) {
        return false;
    }
    vm_statistics64_data_t stats;
    memset(&stats, 0, sizeof(stats));
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host_port = mach_host_self();
    kern_return_t kr = host_statistics64(
        host_port, HOST_VM_INFO64, (host_info64_t)&stats, &count);
    (void)mach_port_deallocate(mach_task_self(), host_port);
    if (kr != KERN_SUCCESS) {
        return false;
    }
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return false;
    }
    uint64_t pages = (uint64_t)stats.active_count
        + (uint64_t)stats.inactive_count
        + (uint64_t)stats.wire_count
        + (uint64_t)stats.speculative_count
        + (uint64_t)stats.compressor_page_count;
    uint64_t reclaimable = (uint64_t)stats.purgeable_count
        + (uint64_t)stats.external_page_count;
    if (pages > reclaimable) {
        pages -= reclaimable;
    }
    sample->ram_total = memory;
    sample->ram_used = pages * (uint64_t)page_size;
    struct xsw_usage swap;
    size_t swap_size = sizeof(swap);
    memset(&swap, 0, sizeof(swap));
    if (sysctlbyname("vm.swapusage", &swap, &swap_size, NULL, 0) == 0) {
        sample->swap_total = swap.xsu_total;
        sample->swap_used = swap.xsu_used;
    }
    sample->memory_available = true;
    return true;
}

static bool read_disk_totals(uint64_t *read_bytes, uint64_t *write_bytes) {
    io_iterator_t iterator = 0;
    CFMutableDictionaryRef matching = IOServiceMatching("IOBlockStorageDriver");
    if (matching == NULL
        || IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) != KERN_SUCCESS) {
        return false;
    }
    uint64_t read_total = 0;
    uint64_t write_total = 0;
    bool found = false;
    io_service_t service = 0;
    while ((service = IOIteratorNext(iterator)) != 0) {
        CFTypeRef value = IORegistryEntryCreateCFProperty(
            service, CFSTR("Statistics"), kCFAllocatorDefault, 0);
        if (value != NULL && CFGetTypeID(value) == CFDictionaryGetTypeID()) {
            CFDictionaryRef statistics = (CFDictionaryRef)value;
            CFTypeRef read_value = CFDictionaryGetValue(
                statistics, CFSTR("Bytes (Read)"));
            CFTypeRef write_value = CFDictionaryGetValue(
                statistics, CFSTR("Bytes (Write)"));
            int64_t read_bytes_value = 0;
            int64_t write_bytes_value = 0;
            if (read_value != NULL
                && CFNumberGetValue(
                    (CFNumberRef)read_value, kCFNumberSInt64Type, &read_bytes_value)) {
                read_total += (uint64_t)read_bytes_value;
                found = true;
            }
            if (write_value != NULL
                && CFNumberGetValue(
                    (CFNumberRef)write_value, kCFNumberSInt64Type, &write_bytes_value)) {
                write_total += (uint64_t)write_bytes_value;
                found = true;
            }
        }
        if (value != NULL) {
            CFRelease(value);
        }
        IOObjectRelease(service);
    }
    IOObjectRelease(iterator);
    if (!found) {
        return false;
    }
    *read_bytes = read_total;
    *write_bytes = write_total;
    return true;
}

static bool interface_exists(const char *name) {
    struct ifaddrs *interfaces = NULL;
    if (getifaddrs(&interfaces) != 0) {
        return false;
    }
    bool found = false;
    for (struct ifaddrs *interface = interfaces; interface != NULL;
         interface = interface->ifa_next) {
        if (interface->ifa_addr != NULL
            && interface->ifa_addr->sa_family == AF_LINK
            && strcmp(interface->ifa_name, name) == 0) {
            found = true;
            break;
        }
    }
    freeifaddrs(interfaces);
    return found;
}

static bool resolve_tb4_interfaces(TTDMonitorNativeSampler *sampler, uint64_t now_ns) {
    if (sampler->tb4_ifnames_resolved) {
        return true;
    }
    /* Rate-limit SystemConfiguration discovery on hosts without TB4 ports. */
    if (sampler->last_tb4_probe_ns != 0 && now_ns > sampler->last_tb4_probe_ns
        && (now_ns - sampler->last_tb4_probe_ns) < 10000000000ULL) {
        return false;
    }
    sampler->last_tb4_probe_ns = now_ns;
    memset(sampler->tb4_ifnames, 0, sizeof(sampler->tb4_ifnames));

    const char *env_override = getenv("TTDD_TB4_INTERFACES");
    if (env_override != NULL && env_override[0] != '\0') {
        const char *comma = strchr(env_override, ',');
        if (comma != NULL) {
            size_t len0 = (size_t)(comma - env_override);
            size_t len1 = strlen(comma + 1);
            if (len0 > 0 && len0 < IFNAMSIZ && len1 > 0 && len1 < IFNAMSIZ) {
                memcpy(sampler->tb4_ifnames[0], env_override, len0);
                sampler->tb4_ifnames[0][len0] = '\0';
                memcpy(sampler->tb4_ifnames[1], comma + 1, len1);
                sampler->tb4_ifnames[1][len1] = '\0';
                sampler->tb4_ifnames_resolved = true;
                return true;
            }
        }
    }

    CFArrayRef interfaces = SCNetworkInterfaceCopyAll();
    if (interfaces == NULL) {
        return false;
    }
    char candidates[8][IFNAMSIZ];
    size_t candidate_count = 0;
    CFIndex total = CFArrayGetCount(interfaces);
    for (CFIndex i = 0; i < total && candidate_count < 8; i++) {
        SCNetworkInterfaceRef iface =
            (SCNetworkInterfaceRef)CFArrayGetValueAtIndex(interfaces, i);
        CFStringRef bsd = SCNetworkInterfaceGetBSDName(iface);
        CFStringRef display = SCNetworkInterfaceGetLocalizedDisplayName(iface);
        if (bsd == NULL || display == NULL) {
            continue;
        }
        /* Skip Thunderbolt Bridge virtual interfaces; only count physical ports. */
        if ((!cf_string_contains(display, "Thunderbolt")
             && !cf_string_contains(display, "thunderbolt"))
            || cf_string_contains(display, "Bridge")
            || cf_string_contains(display, "bridge")) {
            continue;
        }
        char name[IFNAMSIZ];
        if (!CFStringGetCString(bsd, name, (CFIndex)sizeof(name), kCFStringEncodingUTF8)) {
            continue;
        }
        bool duplicate = false;
        for (size_t j = 0; j < candidate_count; j++) {
            if (strcmp(candidates[j], name) == 0) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            snprintf(candidates[candidate_count], IFNAMSIZ, "%s", name);
            candidate_count++;
        }
    }
    CFRelease(interfaces);
    if (candidate_count != 2) {
        /* NB-145 deployment fallback: Mac mini M2 nodes expose three TB4 ports, so
         * discovery above can legitimately find three candidates. When that happens,
         * fall back to the ring's hardcoded en2/en3 pair — but only after validating
         * that both still exist as AF_LINK interfaces. Renumbered hosts are handled
         * by discovery; a host where neither exists reports n/a (network_available
         * stays false) instead of a confident 0 rate. */
        if (interface_exists("en2") && interface_exists("en3")) {
            snprintf(sampler->tb4_ifnames[0], IFNAMSIZ, "en2");
            snprintf(sampler->tb4_ifnames[1], IFNAMSIZ, "en3");
            sampler->tb4_ifnames_resolved = true;
            return true;
        }
        return false;
    }
    if (strcmp(candidates[0], candidates[1]) > 0) {
        snprintf(sampler->tb4_ifnames[0], IFNAMSIZ, "%s", candidates[1]);
        snprintf(sampler->tb4_ifnames[1], IFNAMSIZ, "%s", candidates[0]);
    } else {
        snprintf(sampler->tb4_ifnames[0], IFNAMSIZ, "%s", candidates[0]);
        snprintf(sampler->tb4_ifnames[1], IFNAMSIZ, "%s", candidates[1]);
    }
    sampler->tb4_ifnames_resolved = true;
    return true;
}

static bool read_interface_totals(TTDMonitorNativeSampler *sampler, uint64_t now_ns,
                                  uint32_t rx[2], uint32_t tx[2]) {
    if (!resolve_tb4_interfaces(sampler, now_ns)) {
        return false;
    }
    struct ifaddrs *interfaces = NULL;
    if (getifaddrs(&interfaces) != 0) {
        return false;
    }
    uint32_t rx_totals[2] = {0, 0};
    uint32_t tx_totals[2] = {0, 0};
    bool seen[2] = {false, false};
    for (struct ifaddrs *interface = interfaces; interface != NULL;
         interface = interface->ifa_next) {
        if (interface->ifa_addr == NULL
            || interface->ifa_addr->sa_family != AF_LINK
            || interface->ifa_data == NULL) {
            continue;
        }
        int index = -1;
        if (strcmp(interface->ifa_name, sampler->tb4_ifnames[0]) == 0) {
            index = 0;
        } else if (strcmp(interface->ifa_name, sampler->tb4_ifnames[1]) == 0) {
            index = 1;
        }
        if (index < 0) {
            continue;
        }
        struct if_data *data = (struct if_data *)interface->ifa_data;
        rx_totals[index] = data->ifi_ibytes;
        tx_totals[index] = data->ifi_obytes;
        seen[index] = true;
    }
    freeifaddrs(interfaces);
    if (!seen[0] || !seen[1]) {
        /* If an interface disappeared or renumbered, force re-resolution and report n/a. */
        sampler->tb4_ifnames_resolved = false;
        sampler->have_network = false;
        return false;
    }
    for (int i = 0; i < 2; i++) {
        rx[i] = rx_totals[i];
        tx[i] = tx_totals[i];
    }
    return true;
}

static void read_disk_capacity(TTDMonitorNativeSample *sample) {
    const char *paths[] = {"/System/Volumes/Data", "/"};
    struct statfs info;
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        if (statfs(paths[i], &info) == 0 && info.f_blocks > 0) {
            uint64_t block_size = (uint64_t)info.f_bsize;
            sample->disk_total_bytes = (uint64_t)info.f_blocks * block_size;
            sample->disk_free_bytes = (uint64_t)info.f_bavail * block_size;
            return;
        }
    }
}

void *ttdd_monitor_native_create(void) {
    TTDMonitorNativeSampler *sampler = calloc(1, sizeof(*sampler));
    if (sampler == NULL) {
        return NULL;
    }
    create_io_report_sampler(&sampler->io_report);
    return sampler;
}

void ttdd_monitor_native_destroy(void *opaque) {
    if (opaque == NULL) {
        return;
    }
    TTDMonitorNativeSampler *sampler = (TTDMonitorNativeSampler *)opaque;
    destroy_io_report_sampler(&sampler->io_report);
    free(sampler);
}

bool ttdd_monitor_native_sample(void *opaque, TTDMonitorNativeSample *sample) {
    if (opaque == NULL || sample == NULL) {
        return false;
    }
    TTDMonitorNativeSampler *sampler = (TTDMonitorNativeSampler *)opaque;
    memset(sample, 0, sizeof(*sample));
    sample_io_report(&sampler->io_report, sample);
    double gpu = sample_gpu_utilization();
    if (gpu >= 0.0) {
        sample->gpu_utilization = gpu;
        sample->gpu_available = true;
    }
    read_memory(sample);
    read_disk_capacity(sample);

    uint64_t disk_read = 0;
    uint64_t disk_write = 0;
    uint64_t now = monotonic_ns();
    if (read_disk_totals(&disk_read, &disk_write)) {
        if (sampler->have_disk && now > sampler->previous_disk_ns) {
            double seconds = (double)(now - sampler->previous_disk_ns) / 1000000000.0;
            if (disk_read >= sampler->previous_disk_read) {
                sample->ssd_read_bytes_per_sec =
                    (double)(disk_read - sampler->previous_disk_read) / seconds;
            }
            if (disk_write >= sampler->previous_disk_write) {
                sample->ssd_write_bytes_per_sec =
                    (double)(disk_write - sampler->previous_disk_write) / seconds;
            }
        }
        sampler->previous_disk_read = disk_read;
        sampler->previous_disk_write = disk_write;
        sampler->previous_disk_ns = now;
        sampler->have_disk = true;
        sample->disk_available = true;
    }

    uint32_t rx[2] = {0, 0};
    uint32_t tx[2] = {0, 0};
    if (read_interface_totals(sampler, now, rx, tx)) {
        if (sampler->have_network && now > sampler->previous_network_ns) {
            double seconds = (double)(now - sampler->previous_network_ns) / 1000000000.0;
            uint32_t rx_delta[2];
            uint32_t tx_delta[2];
            for (int i = 0; i < 2; i++) {
                rx_delta[i] = rx[i] - sampler->previous_rx[i];
                tx_delta[i] = tx[i] - sampler->previous_tx[i];
            }
            sample->en2_rx_bytes_per_sec = (double)rx_delta[0] / seconds;
            sample->en2_tx_bytes_per_sec = (double)tx_delta[0] / seconds;
            sample->en3_rx_bytes_per_sec = (double)rx_delta[1] / seconds;
            sample->en3_tx_bytes_per_sec = (double)tx_delta[1] / seconds;
            sample->tb4_rx_bytes_per_sec =
                sample->en2_rx_bytes_per_sec + sample->en3_rx_bytes_per_sec;
            sample->tb4_tx_bytes_per_sec =
                sample->en2_tx_bytes_per_sec + sample->en3_tx_bytes_per_sec;
        }
        for (int i = 0; i < 2; i++) {
            sampler->previous_rx[i] = rx[i];
            sampler->previous_tx[i] = tx[i];
        }
        sampler->previous_network_ns = now;
        sampler->have_network = true;
        sample->network_available = true;
    }
    return true;
}
