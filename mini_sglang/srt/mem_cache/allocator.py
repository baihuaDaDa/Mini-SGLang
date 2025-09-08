from __future__ import annotations

"""
Page-aligned memory pool.
"""

import abc

import torch

from mini_sglang.srt.mem_cache.memory_pool import KVCache
from mini_sglang.srt.utils import next_power_of_2


class BaseTokenToKVPoolAllocator(abc.ABC):
    @abc.abstractmethod
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self._kvcache = kvcache
        self.need_sort = need_sort

        # Initialize with empty tensors instead of None
        self.free_pages = None # available
        self.release_pages = None # release but not available yet
        self.is_not_in_free_group = True
        self.free_group = []

    def debug_print(self) -> str:
        return ""

    def available_size(self):
        return (len(self.free_pages) + len(self.release_pages)) * self.page_size

    def get_kvcache(self):
        return self._kvcache

    def restore_state(self, state):
        self.free_pages, self.release_pages = state

    def backup_state(self):
        return (self.free_pages, self.release_pages)

    def free_group_begin(self):
        self.is_not_in_free_group = False
        self.free_group = []

    def free_group_end(self):
        self.is_not_in_free_group = True
        if self.free_group:
            self.free(torch.cat(self.free_group))

    def merge_and_sort_free(self):
        if len(self.release_pages) > 0:
            self.free_pages = torch.cat((self.free_pages, self.release_pages))
            self.free_pages, _ = torch.sort(self.free_pages)
            self.release_pages = torch.empty(
                (0,), dtype=self.release_pages.dtype, device=self.device
            )

    def alloc_extend(self, *args, **kwargs):
        raise NotImplementedError("alloc_extend is only for paged allocator")

    def alloc_decode(self, *args, **kwargs):
        raise NotImplementedError("alloc_decode is only for paged allocator")

    @abc.abstractmethod
    def clear(self):
        raise NotImplementedError()

    @abc.abstractmethod
    def alloc(self, need_size: int):
        raise NotImplementedError()

    @abc.abstractmethod
    def free(self, free_index: torch.Tensor):
        raise NotImplementedError()


class TokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """An allocator managing the indices to kv cache data. page_size == 1"""

    def __init__(
        self,
        size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        super().__init__(size, 1, dtype, device, kvcache, need_sort)
        self.clear()

    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )
        self.is_not_in_free_group = True
        self.free_group = []
        self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)

    def available_size(self):
        # To avoid minor "len(free_pages) * 1" overhead
        return len(self.free_pages) + len(self.release_pages)

    def alloc(self, need_size: int):
        if self.need_sort and need_size > len(self.free_pages):
            self.merge_and_sort_free()

        if need_size > len(self.free_pages):
            return None

        select_index = self.free_pages[:need_size]
        self.free_pages = self.free_pages[need_size:]
        return select_index

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.is_not_in_free_group:
            if self.need_sort:
                self.release_pages = torch.cat((self.release_pages, free_index))
            else:
                self.free_pages = torch.cat((self.free_pages, free_index))
        else:
            self.free_group.append(free_index)


class PagedTokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """
    An allocator managing the indices to kv cache data.

    This class has the same interface as `TokenToKVPoolAllocator` but the output
    of one request is always page-aligned.
    """

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        super().__init__(size, page_size, dtype, device, kvcache, need_sort)
        self.num_pages = size // page_size
        self.clear()

    def alloc(self, need_size: int):
        # page-aligned allocation, returning contiguous indices of pages
        assert need_size % self.page_size == 0, "The allocation size should be page-aligned"

        num_pages = need_size // self.page_size
        if self.need_sort and num_pages > len(self.free_pages):
            self.merge_and_sort_free()
        
        if num_pages > len(self.free_pages):
            return None

        out_pages = self.free_pages[:num_pages]
        self.free_pages = self.free_pages[num_pages:]

        out_indices = (
            out_pages[:, None] * self.page_size
            + torch.arange(self.page_size, device=self.device)
        ).reshape(-1)

        return out_indices

    # torch impl
    def _alloc_extend_kernel(
        self,
        prefix_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
        out_indices: torch.Tensor,
    ):
        bs = len(prefix_lens)

        # calculate total extend lengths and new page counts
        total_extend_lens = 0
        total_new_pages = 0
        
        # output offset
        current_extend_offset = 0
        current_page_offset = 0

        for i in range(bs):
            seq_len = seq_lens[i].item()
            pre_len = prefix_lens[i].item()
            extend_len = seq_len - pre_len

            # calculate page information
            num_pages_after = (seq_len + self.page_size - 1) // self.page_size
            num_pages_after_full = seq_len // self.page_size
            num_pages_before = (pre_len + self.page_size - 1) // self.page_size
            num_new_pages = num_pages_after - num_pages_before

            # update total extend lengths and new pages counts
            total_extend_lens += extend_len
            total_new_pages += num_new_pages

            # Part 1: Fill old partial pages
            last_loc_val = last_loc[i].item()
            num_part1 = min(seq_len, num_pages_before * self.page_size) - pre_len
            
            for offset in range(self.page_size):
                if offset < num_part1:
                    out_indices[current_extend_offset + offset] = last_loc_val + 1 + offset
            
            # old partial pages are enough
            if pre_len + num_part1 == seq_len:
                current_extend_offset += extend_len
                current_page_offset += num_new_pages
                continue

            # Part 2: Fill new complete pages
            num_part2 = ((num_pages_after_full - num_pages_before) * self.page_size)
            
            for offset in range(num_part2):
                page_idx = current_page_offset + offset // self.page_size
                if page_idx < len(self.free_pages):
                    page_start = self.free_pages[page_idx].item()
                    out_indices[current_extend_offset + num_part1 + offset] = (
                        page_start * self.page_size + offset % self.page_size
                    )
                else:
                    raise RuntimeError("Not enough free pages in kv cache when prefilling.")

            # page-aligned
            if pre_len + num_part1 + num_part2 == seq_len:
                current_extend_offset += extend_len
                current_page_offset += num_new_pages
                continue

            # Part 3: Fill new partial pages
            num_part3 = seq_len - num_pages_after_full * self.page_size
            if num_new_pages > 0:
                start_page_idx = current_page_offset + num_new_pages - 1
                if start_page_idx < len(self.free_pages):
                    start_loc_val = self.free_pages[start_page_idx].item()
                    
                    for offset in range(self.page_size):
                        if offset < num_part3:
                            out_indices[current_extend_offset + num_part1 + num_part2 + offset] = (
                                start_loc_val * self.page_size + offset
                            )
                
                else:
                    raise RuntimeError("Not enough free pages in kv cache when prefilling.")

            current_extend_offset += extend_len
            current_page_offset += num_new_pages
        
        return total_new_pages, total_extend_lens

    # torch impl
    def _alloc_decode_kernel(
        self,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
        out_indices: torch.Tensor,
    ):
        bs = len(seq_lens)

        # calculate total new pages
        total_new_pages = 0
        
        # output offset
        current_page_offset = 0
        
        for i in range(bs):
            seq_len = seq_lens[i].item()
            pre_len = seq_len - 1
            
            # calculate page information
            num_pages_after = (seq_len + self.page_size - 1) // self.page_size
            num_pages_before = (pre_len + self.page_size - 1) // self.page_size
            num_new_pages = num_pages_after - num_pages_before
            
            total_new_pages += num_new_pages
            
            if num_new_pages == 0:
                # space left in old pages
                last_loc_val = last_loc[i].item()
                out_indices[i] = last_loc_val + 1
            else:
                # current page is full, need to allocate new pages
                if current_page_offset < len(self.free_pages):
                    page = self.free_pages[current_page_offset].item()
                    out_indices[i] = page * self.page_size
                else:
                    raise RuntimeError("Not enough free pages in kv cache when decoding.")

            current_page_offset += num_new_pages

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ):
        # Check that last_loc and prefix_lens are page-aligned
        assert torch.all(
            (last_loc + 1) % self.page_size == prefix_lens % self.page_size
        )

        bs = len(prefix_lens)
        # "bs" pages are allocated for the worst case;
        # "1" page is allocated for safety buffer.
        num_pages = extend_num_tokens // self.page_size + bs + 1
        if self.need_sort and num_pages > len(self.free_pages):
            self.merge_and_sort_free()

        if num_pages > len(self.free_pages):
            return None

        out_indices = torch.empty(
            (extend_num_tokens,), dtype=torch.int64, device=self.device
        )
        total_new_pages, total_extend_lens = self._alloc_extend_kernel(
            prefix_lens,
            seq_lens,
            last_loc,
            out_indices,
        )

        # Check after alloc kernel
        assert len(torch.unique(out_indices)) == len(out_indices)
        assert total_extend_lens == extend_num_tokens

        if total_new_pages > len(self.free_pages):
            return None

        self.free_pages = self.free_pages[total_new_pages:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        assert torch.all(
            (last_loc + 2) % self.page_size == seq_lens % self.page_size
        )

        bs = len(seq_lens)
        if self.need_sort and bs > len(self.free_pages):
            self.merge_and_sort_free()

        out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
        total_new_pages = self._alloc_decode_kernel(
            seq_lens,
            last_loc,
            out_indices,
        )

        assert len(torch.unique(out_indices)) == len(out_indices)

        if total_new_pages > len(self.free_pages):
            return None

        self.free_pages = self.free_pages[total_new_pages:]
        return out_indices

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if self.is_not_in_free_group:
            free_page_indices = torch.unique(free_index // self.page_size)
            if self.need_sort:
                self.release_pages = torch.cat((free_page_indices, self.release_pages))
            else:
                self.free_pages = torch.cat((free_page_indices, self.free_pages))
        else:
            self.free_group.append(free_index)

        assert len(torch.unique(self.free_pages)) == len(self.free_pages)

    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(
            1, self.num_pages + 1, dtype=torch.int64, device=self.device
        )
        self.is_not_in_free_group = True
        self.free_group = []
        self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
