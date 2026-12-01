/* Automatic TB4 Ring Router:
 * - Auto-identifies local node (1..4) from permanent en2/en3 hardware MACs
 * - Computes optimal 1-hop (direct) or 2-hop (dual-path CW + CCW) TB4 endpoints
 *   for every (src, dst) pair in the 4-node Mac Mini M2 ring.
 */

#ifndef WEBTRANSPORT_TB4_RING_ROUTER_H
#define WEBTRANSPORT_TB4_RING_ROUTER_H

#include <ifaddrs.h>
#include <net/if_dl.h>
#include <stdint.h>
#include <string.h>

#include "tb4_ring_topology.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wt_tb4_route_plan {
  uint8_t src_id;
  uint8_t dst_id;
  uint8_t hops;          /* 1 or 2 */
  uint8_t path_count;    /* 1 for 1-hop, 2 for 2-hop (CW + CCW) */
  const char *path_ip[2];
  const char *path_label[2];
} wt_tb4_route_plan_t;

/* Canonical TB4 /30 link IPs for each node's en2 (CCW) and en3 (CW) ports. */
static const char *WT_TB4_CCW_IP[WT_TB4_RING_NODE_COUNT] = {
    "10.44.41.1", /* node1 en2 (from node4) */
    "10.44.12.2", /* node2 en2 (from node1) */
    "10.44.23.2", /* node3 en2 (from node2) */
    "10.44.34.2", /* node4 en2 (from node3) */
};

static const char *WT_TB4_CW_IP[WT_TB4_RING_NODE_COUNT] = {
    "10.44.12.1", /* node1 en3 (from node2) */
    "10.44.23.1", /* node2 en3 (from node3) */
    "10.44.34.1", /* node3 en3 (from node4) */
    "10.44.41.2", /* node4 en3 (from node1) */
};

/* Auto-detect local node_id (1..4):
 * 1. Permanent en2/en3 hardware MAC via AF_LINK (IP-independent when permitted)
 * 2. Fallback to en2/en3 TB4 IP via AF_INET (when macOS redacts AF_LINK MACs for non-root)
 * 3. Fallback to hostname ("Node1".."Node4")
 */
static inline uint8_t wt_tb4_detect_local_node_id(void) {
  struct ifaddrs *ifap = NULL;
  uint8_t found = 0U;
  if (getifaddrs(&ifap) == 0) {
    for (struct ifaddrs *ifa = ifap; ifa != NULL && found == 0U; ifa = ifa->ifa_next) {
      if (ifa->ifa_addr == NULL) continue;
      if (ifa->ifa_addr->sa_family == AF_LINK) {
        struct sockaddr_dl *sdl = (struct sockaddr_dl *)ifa->ifa_addr;
        if (sdl->sdl_alen == 6) {
          const wt_tb4_ring_node_t *node = wt_tb4_ring_find_by_mac((const uint8_t *)LLADDR(sdl));
          if (node != NULL) found = node->node_id;
        }
      } else if (ifa->ifa_addr->sa_family == AF_INET) {
        char ip[32];
        struct sockaddr_in *sin = (struct sockaddr_in *)ifa->ifa_addr;
        if (inet_ntop(AF_INET, &sin->sin_addr, ip, sizeof(ip)) != NULL) {
          for (size_t i = 0U; i < WT_TB4_RING_NODE_COUNT; i++) {
            if (strcmp(ip, WT_TB4_CCW_IP[i]) == 0 || strcmp(ip, WT_TB4_CW_IP[i]) == 0) {
              found = (uint8_t)(i + 1U);
              break;
            }
          }
        }
      }
    }
    freeifaddrs(ifap);
  }
  if (found == 0U) {
    char host[64];
    if (gethostname(host, sizeof(host)) == 0) {
      for (char *p = host; *p != '\0'; p++) {
        if (*p >= '1' && *p <= '4') {
          found = (uint8_t)(*p - '0');
          break;
        }
      }
    }
  }
  return found;
}

/* Compute optimal 1-hop or dual-path 2-hop TB4 route plan for any (src_id, dst_id). */
static inline int wt_tb4_plan_route(uint8_t src_id, uint8_t dst_id, wt_tb4_route_plan_t *out) {
  if (out == NULL || src_id < 1U || src_id > 4U || dst_id < 1U || dst_id > 4U || src_id == dst_id) {
    return -1;
  }
  memset(out, 0, sizeof(*out));
  out->src_id = src_id;
  out->dst_id = dst_id;
  uint8_t cw_dist = (uint8_t)((dst_id - src_id + 4U) % 4U);
  if (cw_dist == 1U) {
    /* 1-hop clockwise: dst's CCW port (en2) faces us directly */
    out->hops = 1U;
    out->path_count = 1U;
    out->path_ip[0] = WT_TB4_CCW_IP[dst_id - 1U];
    out->path_label[0] = "1-hop-CW";
  } else if (cw_dist == 3U) {
    /* 1-hop counter-clockwise: dst's CW port (en3) faces us directly */
    out->hops = 1U;
    out->path_count = 1U;
    out->path_ip[0] = WT_TB4_CW_IP[dst_id - 1U];
    out->path_label[0] = "1-hop-CCW";
  } else {
    /* 2-hop opposite node: stripe BOTH clockwise (dst's en2) AND counter-clockwise (dst's en3) */
    out->hops = 2U;
    out->path_count = 2U;
    out->path_ip[0] = WT_TB4_CCW_IP[dst_id - 1U];
    out->path_label[0] = "2-hop-CW";
    out->path_ip[1] = WT_TB4_CW_IP[dst_id - 1U];
    out->path_label[1] = "2-hop-CCW";
  }
  return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* WEBTRANSPORT_TB4_RING_ROUTER_H */
