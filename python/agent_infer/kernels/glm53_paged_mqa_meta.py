PAGE_SIZE = 64


def plan_block_table(ks, ke, pack_slots, page_size=PAGE_SIZE):
    """把每行可见窗口映射成物理页表。

    ks/ke 是 packed 槽位空间中的可见窗口；pack_slots 是请求页表展开后的
    物理槽位。每行从 ks 开始按 page_size 取页首槽位，页内偏移由 top-k 列号
    决定，因此不要求物理页连续。
    """
    starts, ends = list(ks), list(ke)
    if len(starts) != len(ends):
        raise ValueError("ks/ke 行数不一致")
    if page_size <= 0 or page_size & (page_size - 1):
        raise ValueError(f"page_size 必须是 2 的幂，实际 {page_size}")
    tables, lengths = [], []
    for row, (start, end) in enumerate(zip(starts, ends, strict=True)):
        start, end = int(start), int(end)
        length = end - start
        if start < 0:
            raise ValueError(f"行 {row} 的 ks 为负: {start}")
        if length < 0:
            raise ValueError(f"行 {row} 的可见窗口为负: ks={start} ke={end}")
        pages = (length + page_size - 1) // page_size
        table = []
        for page_index in range(pages):
            slot_index = start + page_index * page_size
            if slot_index >= len(pack_slots):
                raise ValueError(
                    f"行 {row} 的逻辑页 {page_index} 超出 pack_slots: {slot_index}")
            slot = int(pack_slots[slot_index])
            if slot < 0:
                raise ValueError(f"行 {row} 的逻辑页 {page_index} 指向负槽位 {slot}")
            if slot % page_size:
                raise ValueError(
                    f"行 {row} 的逻辑页 {page_index} 槽位 {slot} 未按 {page_size} 对齐")
            table.append(slot // page_size)
        tables.append(table)
        lengths.append(length)
    max_pages = max((len(table) for table in tables), default=0)
    block_table = [table + [0] * (max_pages - len(table)) for table in tables]
    return block_table, lengths, max_pages


def map_topk_to_slots(raw_indices, block_table, page_size=PAGE_SIZE):
    """把每行相对逻辑列的 top-k 结果映射为物理槽位。"""
    if len(raw_indices) != len(block_table):
        raise ValueError("top-k 行数与页表行数不一致")
    mapped = []
    for row, (values, table) in enumerate(zip(raw_indices, block_table, strict=True)):
        row_slots = []
        for value in values:
            value = int(value)
            if value < 0:
                row_slots.append(-1)
                continue
            page_index, offset = divmod(value, page_size)
            if page_index >= len(table):
                raise ValueError(
                    f"行 {row} 的 top-k 列 {value} 超出页表宽度 {len(table)}")
            row_slots.append(table[page_index] * page_size + offset)
        mapped.append(row_slots)
    return mapped


def visible_slots(ks, ke, pack_slots):
    """按可见窗口直接展开物理槽位，作为页表映射的参考。"""
    result = []
    for row, (start, end) in enumerate(zip(ks, ke, strict=True)):
        start, end = int(start), int(end)
        if start < 0 or end < start or end > len(pack_slots):
            raise ValueError(f"行 {row} 的可见窗口越界: ks={start} ke={end}")
        result.append([int(pack_slots[position]) for position in range(start, end)])
    return result


def logical_topk_to_slots(raw_indices, ks, pack_slots):
    """把相对 ks 的逻辑 top-k 列直接映射到物理槽位，作为页表路径的参考。"""
    if len(raw_indices) != len(ks):
        raise ValueError("top-k 行数与 ks 行数不一致")
    mapped = []
    for row, (values, start) in enumerate(zip(raw_indices, ks, strict=True)):
        start = int(start)
        row_slots = []
        for value in values:
            value = int(value)
            if value < 0:
                row_slots.append(-1)
                continue
            position = start + value
            if position >= len(pack_slots):
                raise ValueError(f"行 {row} 的逻辑列 {value} 超出 pack_slots")
            row_slots.append(int(pack_slots[position]))
        mapped.append(row_slots)
    return mapped
