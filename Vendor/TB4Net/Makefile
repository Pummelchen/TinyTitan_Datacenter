CC ?= cc
CFLAGS ?= -O2 -mcpu=apple-m2 -std=c99 -Wall -Wextra -arch arm64
OPENSSL_INC ?= /opt/homebrew/include
OPENSSL_LIB ?= /opt/homebrew/lib

.PHONY: all clean

all: build/wt-tb4-turbo build/wt-tb4-l2 build/wt-tb4-router build/wt-tb4-collective

build:
	mkdir -p build

build/wt-tb4-turbo: c99/wt-tb4-turbo.c | build
	$(CC) $(CFLAGS) -I$(OPENSSL_INC) -L$(OPENSSL_LIB) $< -lcrypto -lpthread -o $@

build/wt-tb4-l2: c99/wt-tb4-l2.c | build
	$(CC) $(CFLAGS) $< -o $@

build/wt-tb4-router: c99/wt-tb4-router.c c99/tb4_ring_router.h c99/tb4_ring_topology.h | build
	$(CC) $(CFLAGS) -Ic99 -I$(OPENSSL_INC) -L$(OPENSSL_LIB) c99/wt-tb4-router.c -lcrypto -lpthread -o $@

build/wt-tb4-collective: c99/wt-tb4-collective.c c99/tb4_ring_router.h c99/tb4_ring_topology.h | build
	$(CC) $(CFLAGS) -Ic99 c99/wt-tb4-collective.c -o $@

clean:
	rm -rf build
