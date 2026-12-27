"""Layer 2: paged KV cache.

KV memory is one big pool of fixed-size blocks per layer. A sequence owns a *block table*
(list of block ids) instead of one contiguous buffer, so memory is handed out on demand
and returned the moment a request finishes. No per-request max-length reservation.

Block 0 is reserved as a null block: block tables are padded with it, and the attention
mask guarantees it is never read as real data.
"""
import mlx.core as mx


class BlockAllocator:
    def __init__(self, num_blocks):
        self.free = list(range(num_blocks - 1, 0, -1))  # 0 is the null block
        self.total = num_blocks - 1

    def can_alloc(self, n):
        return len(self.free) >= n

    def alloc(self):
        return self.free.pop()

    def release(self, blocks):
        self.free.extend(blocks)

    @property
    def used(self):
        return self.total - len(self.free)


class PagedCache:
    """Pool storage + a per-step 'plan' that the engine sets before each forward pass.

    plan.write_blocks/write_slots [B,T]: where each new token's K/V goes.
    plan.tables [B,nb]: block ids to gather, padded with the null block.
    """

    def __init__(self, cfg, num_blocks, block_size, dtype=mx.bfloat16):
        self.block_size = block_size
        shape = (num_blocks, cfg.kv_heads, block_size, cfg.head_dim)
        self.k = [mx.zeros(shape, dtype) for _ in range(cfg.layers)]
        self.v = [mx.zeros(shape, dtype) for _ in range(cfg.layers)]
        self.alloc = BlockAllocator(num_blocks)
        self.plan = None
        self.bytes_per_block = 2 * cfg.layers * cfg.kv_heads * block_size * cfg.head_dim * dtype.size

    def set_plan(self, write_blocks, write_slots, tables):
        self.plan = (write_blocks, write_slots, tables)

    def update_and_fetch(self, layer, k, v):
        wb, ws, tables = self.plan
        # k: [B,Hkv,T,D] -> scatter into pool[wb[b,t], :, ws[b,t], :]
        self.k[layer][wb, :, ws, :] = k.transpose(0, 2, 1, 3)
        self.v[layer][wb, :, ws, :] = v.transpose(0, 2, 1, 3)
        B, nb = tables.shape
        _, H, bs, D = self.k[layer].shape
        # gather every block of every sequence: [B,nb,H,bs,D] -> [B,H,nb*bs,D]
        K = self.k[layer][tables].transpose(0, 2, 1, 3, 4).reshape(B, H, nb * bs, D)
        V = self.v[layer][tables].transpose(0, 2, 1, 3, 4).reshape(B, H, nb * bs, D)
        return K, V
