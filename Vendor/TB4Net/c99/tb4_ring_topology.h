/* Hardcoded hardware topology for the 4-node Mac Mini M2 Thunderbolt 4 ring.
 * Uses permanent per-USB-C-port hardware MAC addresses (independent of IP assignment).
 */

#ifndef WEBTRANSPORT_TB4_RING_TOPOLOGY_H
#define WEBTRANSPORT_TB4_RING_TOPOLOGY_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WT_TB4_RING_NODE_COUNT 4U

typedef struct wt_tb4_ring_node {
  uint8_t node_id;           /* 1..4 */
  const char *name;          /* "node1".."node4" */
  const char *ccw_iface;     /* Thunderbolt 1 ("en2") */
  uint8_t ccw_mac[6];        /* Permanent hardware MAC of en2 */
  uint8_t ccw_peer_id;       /* Counter-clockwise neighbor node_id */
  const char *cw_iface;      /* Thunderbolt 2 ("en3") */
  uint8_t cw_mac[6];         /* Permanent hardware MAC of en3 */
  uint8_t cw_peer_id;        /* Clockwise neighbor node_id */
} wt_tb4_ring_node_t;

static const wt_tb4_ring_node_t WT_TB4_RING_NODES[WT_TB4_RING_NODE_COUNT] = {
    {
        1U,
        "node1",
        "en2",
        {0x36U, 0x8fU, 0xa6U, 0x58U, 0x89U, 0x40U},
        4U,
        "en3",
        {0x36U, 0x8fU, 0xa6U, 0x58U, 0x89U, 0x44U},
        2U,
    },
    {
        2U,
        "node2",
        "en2",
        {0x36U, 0x3dU, 0x2fU, 0x85U, 0x0dU, 0x00U},
        1U,
        "en3",
        {0x36U, 0x3dU, 0x2fU, 0x85U, 0x0dU, 0x04U},
        3U,
    },
    {
        3U,
        "node3",
        "en2",
        {0x36U, 0x48U, 0x93U, 0xf5U, 0xc9U, 0x40U},
        2U,
        "en3",
        {0x36U, 0x48U, 0x93U, 0xf5U, 0xc9U, 0x44U},
        4U,
    },
    {
        4U,
        "node4",
        "en2",
        {0x36U, 0xc7U, 0x10U, 0xc0U, 0x16U, 0x00U},
        3U,
        "en3",
        {0x36U, 0xc7U, 0x10U, 0xc0U, 0x16U, 0x04U},
        1U,
    },
};

/* Identify a ring node from either of its permanent TB4 hardware MAC addresses. */
static inline const wt_tb4_ring_node_t *wt_tb4_ring_find_by_mac(const uint8_t mac[6]) {
  for (size_t i = 0U; i < WT_TB4_RING_NODE_COUNT; i++) {
    if (memcmp(WT_TB4_RING_NODES[i].ccw_mac, mac, 6U) == 0 ||
        memcmp(WT_TB4_RING_NODES[i].cw_mac, mac, 6U) == 0) {
      return &WT_TB4_RING_NODES[i];
    }
  }
  return NULL;
}

static inline const wt_tb4_ring_node_t *wt_tb4_ring_find_by_id(uint8_t node_id) {
  if (node_id < 1U || node_id > WT_TB4_RING_NODE_COUNT) return NULL;
  return &WT_TB4_RING_NODES[node_id - 1U];
}

#ifdef __cplusplus
}
#endif

#endif /* WEBTRANSPORT_TB4_RING_TOPOLOGY_H */
