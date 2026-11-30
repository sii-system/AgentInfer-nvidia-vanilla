import struct

import msgpack


MAGIC = b"PPX1"
VERSION = 1
SCHEMA = "pp2-mtp-v1"
HEADER = struct.Struct("<4sBBBBIQ")
MAX_METADATA_BYTES = 16 * 1024 * 1024
KIND_CODES = {"forward": 1, "sample": 2, "control": 3}
CODE_KINDS = {code: kind for kind, code in KIND_CODES.items()}
DTYPE_BYTES = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "int32": 4,
    "int64": 8,
    "uint8": 1,
    "bool": 1,
}


class Array:
    __slots__ = ("dtype", "shape", "data")

    def __init__(self, dtype, shape, data):
        self.dtype = dtype
        self.shape = tuple(shape)
        self.data = data


class Frame:
    __slots__ = ("kind", "metadata", "arrays", "legacy", "obj")

    def __init__(self, kind, metadata, arrays, legacy=False, obj=None):
        self.kind = kind
        self.metadata = metadata
        self.arrays = arrays
        self.legacy = legacy
        self.obj = obj


def _nbytes(dtype, shape):
    if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
        raise ValueError(f"不支持的 PP tensor dtype: {dtype}")
    if not isinstance(shape, (list, tuple)):
        raise ValueError(f"PP tensor shape 必须是 list/tuple: {shape}")
    count = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            raise ValueError(f"PP tensor shape 非法: {shape}")
        count *= dim
    return count * DTYPE_BYTES[dtype]


def _buffer_view(buffer):
    view = memoryview(buffer)
    if view.nbytes == 0:
        return memoryview(b"")
    if view.ndim != 1 or view.format != "B":
        view = view.cast("B")
    return view


def _array_descriptor(name, dtype, shape, buffer):
    if not isinstance(name, str) or not name:
        raise ValueError("PP array 名称必须是非空字符串")
    shape = tuple(shape)
    view = _buffer_view(buffer)
    expected = _nbytes(dtype, shape)
    if view.nbytes != expected:
        raise ValueError(
            f"PP array {name} 字节数 {view.nbytes} 与 {dtype}{shape} 期望 {expected} 不一致")
    return {"name": name, "dtype": dtype, "shape": list(shape), "nbytes": expected}, view


def encode_frame(kind, metadata, arrays=()):
    if kind not in KIND_CODES:
        raise ValueError(f"未知 PP 帧类型: {kind}")
    if not isinstance(metadata, dict):
        raise ValueError("PP metadata 必须是 dict")
    payload = dict(metadata)
    payload["kind"] = kind
    payload.setdefault("schema", SCHEMA)
    descriptors, views, names = [], [], set()
    for name, dtype, shape, buffer in arrays:
        if name in names:
            raise ValueError(f"PP array 重名: {name}")
        names.add(name)
        descriptor, view = _array_descriptor(name, dtype, shape, buffer)
        descriptors.append(descriptor)
        if view.nbytes:
            views.append(view)
    payload["arrays"] = descriptors
    meta = msgpack.packb(payload, use_bin_type=True)
    if len(meta) > MAX_METADATA_BYTES:
        raise ValueError(f"PP metadata {len(meta)} 字节超过上限 {MAX_METADATA_BYTES}")
    total = sum(item["nbytes"] for item in descriptors)
    header = HEADER.pack(MAGIC, VERSION, KIND_CODES[kind], 0, 0, len(meta), total)
    return header, meta, views


def _send_iov(sock, iov):
    iov = [memoryview(item) for item in iov if item]
    if not iov:
        return
    if hasattr(sock, "sendmsg"):
        index = 0
        while index < len(iov):
            sent = sock.sendmsg(iov[index:])
            if sent <= 0:
                raise RuntimeError("PP socket 发送没有进展")
            while sent and index < len(iov):
                view = iov[index]
                if sent >= view.nbytes:
                    sent -= view.nbytes
                    index += 1
                else:
                    iov[index] = view[sent:]
                    sent = 0
        return
    for item in iov:
        sock.sendall(item)


def send_message(sock, kind, metadata, arrays=()):
    header, meta, views = encode_frame(kind, metadata, arrays)
    _send_iov(sock, [header, meta, *views])


def send_batch(sock, messages):
    iov = []
    for kind, metadata, arrays in messages:
        header, meta, views = encode_frame(kind, metadata, arrays)
        iov.extend((header, meta, *views))
    _send_iov(sock, iov)


def send_legacy(sock, payload):
    data = _buffer_view(payload)
    if not data.nbytes:
        raise ValueError("旧 PP 协议帧不能为空")
    _send_iov(sock, [data.nbytes.to_bytes(8, "little"), data])


def recv_exact(sock, size):
    if size < 0:
        raise ValueError("PP 接收长度不能为负")
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        count = sock.recv_into(view[offset:], size - offset)
        if not count:
            raise RuntimeError("PP 对端连接提前关闭")
        offset += count
    return data


def _decode_arrays(sock, descriptors, payload_len):
    arrays = {}
    total = 0
    for descriptor in descriptors:
        if not isinstance(descriptor, dict):
            raise ValueError("PP array descriptor 必须是 dict")
        name = descriptor.get("name")
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        size = descriptor.get("nbytes")
        if not isinstance(name, str) or not name or name in arrays:
            raise ValueError(f"PP array 名称非法或重复: {name}")
        if not isinstance(shape, list):
            raise ValueError(f"PP array {name} shape 必须是 list")
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"PP array {name} nbytes 非法")
        expected = _nbytes(dtype, shape)
        if size != expected:
            raise ValueError(
                f"PP array {name} 声明 {size} 字节，与 {dtype}{shape} 期望 {expected} 不一致")
        data = bytearray(size)
        if size:
            view = memoryview(data)
            offset = 0
            while offset < size:
                count = sock.recv_into(view[offset:], size - offset)
                if not count:
                    raise RuntimeError("PP 对端在 tensor payload 中提前关闭")
                offset += count
        arrays[name] = Array(dtype, shape, data)
        total += size
    if total != payload_len:
        raise ValueError(f"PP payload 长度 {payload_len} 与 array 总和 {total} 不一致")
    return arrays


def recv_message(sock, legacy_decoder=None):
    prefix = recv_exact(sock, 8)
    if bytes(prefix[:4]) != MAGIC:
        size = int.from_bytes(prefix, "little")
        if size <= 0:
            raise ValueError(f"旧 PP 协议帧长度非法: {size}")
        if legacy_decoder is None:
            raise ValueError("收到旧 PP 协议帧，但没有提供 legacy_decoder")
        payload = recv_exact(sock, size)
        return Frame("legacy", {}, {}, legacy=True, obj=legacy_decoder(bytes(payload)))
    rest = recv_exact(sock, HEADER.size - 8)
    magic, version, code, flags, reserved, meta_len, payload_len = HEADER.unpack(prefix + rest)
    if magic != MAGIC:
        raise ValueError(f"PP magic 不一致: {magic!r}")
    if version != VERSION:
        raise ValueError(f"不支持的 PP 协议版本: {version}")
    if code not in CODE_KINDS:
        raise ValueError(f"未知 PP 帧类型码: {code}")
    if flags or reserved:
        raise ValueError(f"PP 帧 flags/reserved 必须为 0: {flags}/{reserved}")
    if meta_len > MAX_METADATA_BYTES:
        raise ValueError(f"PP metadata {meta_len} 字节超过上限 {MAX_METADATA_BYTES}")
    meta_bytes = recv_exact(sock, meta_len)
    metadata = msgpack.unpackb(bytes(meta_bytes), raw=False)
    if not isinstance(metadata, dict):
        raise ValueError("PP metadata 必须是 dict")
    kind = CODE_KINDS[code]
    if metadata.get("kind") != kind:
        raise ValueError(f"PP header kind={kind} 与 metadata kind={metadata.get('kind')} 不一致")
    descriptors = metadata.get("arrays")
    if not isinstance(descriptors, list):
        raise ValueError("PP metadata 缺少 arrays 列表")
    arrays = _decode_arrays(sock, descriptors, payload_len)
    return Frame(kind, metadata, arrays)


def recv_batch(sock, count, legacy_decoder=None):
    if count < 0:
        raise ValueError("PP 批量接收数量不能为负")
    return [recv_message(sock, legacy_decoder=legacy_decoder) for _ in range(count)]


def _require_int_list(plan, key, length):
    values = plan.get(key)
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"PP plan.{key} 长度必须是 {length}")
    if any(not isinstance(value, int) for value in values):
        raise ValueError(f"PP plan.{key} 必须是 int 列表")
    return values


def _require_float_list(plan, key, length):
    values = plan.get(key)
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"PP plan.{key} 长度必须是 {length}")
    if any(not isinstance(value, (int, float)) for value in values):
        raise ValueError(f"PP plan.{key} 必须是数值列表")
    return values


def validate_plan(plan, rows):
    if not isinstance(plan, dict):
        raise ValueError("PP plan 必须是 dict")
    if rows < 0:
        raise ValueError("PP plan rows 不能为负")
    _require_int_list(plan, "tokens", rows)
    _require_int_list(plan, "sources", rows)
    _require_int_list(plan, "positions", rows)
    slots = plan.get("slots")
    legacy_slots = slots is None
    if not legacy_slots and (not isinstance(slots, list) or
                             any(not isinstance(value, int) for value in slots)):
        raise ValueError("PP plan.slots 必须是 int 列表")
    qo = plan.get("qo_indptr")
    if not isinstance(qo, list) or not qo or qo[0] != 0 or qo[-1] != rows:
        raise ValueError("PP plan.qo_indptr 必须从 0 开始并以 rows 结束")
    if any(not isinstance(value, int) or value < 0 for value in qo):
        raise ValueError("PP plan.qo_indptr 必须是非负 int 列表")
    if any(qo[index] >= qo[index + 1] for index in range(len(qo) - 1)):
        raise ValueError("PP plan.qo_indptr 必须严格递增")
    request_count = len(qo) - 1
    if not legacy_slots and len(slots) != request_count:
        raise ValueError("PP plan.slots 数量必须等于请求数")
    if not legacy_slots and len(set(slots)) != len(slots):
        raise ValueError("PP plan.slots 不能重复")

    sample_slots = _require_int_list(plan, "sample_slots", len(plan.get("sample_slots", [])))
    count = len(sample_slots)
    _require_float_list(plan, "temperature", count)
    _require_float_list(plan, "top_p", count)
    _require_int_list(plan, "top_k", count)
    widths = plan.get("speculative_widths")
    if widths:
        _require_int_list(plan, "speculative_widths", count)
        if any(width <= 0 for width in widths):
            raise ValueError("PP plan.speculative_widths 必须为正")
    else:
        widths = [1] * count
    max_reached = plan.get("sample_max_reached")
    if max_reached:
        if (len(max_reached) != count or
                any(not isinstance(value, (bool, int)) or value not in (0, 1)
                    for value in max_reached)):
            raise ValueError("PP plan.sample_max_reached 长度或类型非法")

    sample_rows = _require_int_list(plan, "sample_rows", sum(widths))
    if legacy_slots:
        # 旧协议计划没有 slots 字段，无法把 sample_slots 映射回 qo 区间；只校验范围。
        if any(row < 0 or row >= rows for row in sample_rows):
            raise ValueError("PP plan.sample_rows 超出 rows 范围")
        if any(sample_rows[index] > sample_rows[index + 1]
               for index in range(len(sample_rows) - 1)):
            raise ValueError("PP plan.sample_rows 必须非递减")
    else:
        slot_position = {slot: index for index, slot in enumerate(slots)}
        offset = 0
        for slot, width in zip(sample_slots, widths):
            if slot not in slot_position:
                raise ValueError(f"PP plan.sample_slots 包含未知请求槽 {slot}")
            position = slot_position[slot]
            begin, end = qo[position], qo[position + 1]
            if width > end - begin:
                raise ValueError(f"PP 请求槽 {slot} 的验证宽度 {width} 超过行数 {end - begin}")
            expected = list(range(end - width, end))
            actual = sample_rows[offset:offset + width]
            if actual != expected:
                raise ValueError(
                    f"PP 请求槽 {slot} 的 accept 行位置 {actual} 与期望 {expected} 不一致")
            offset += width

    writes = _require_int_list(plan, "writes", rows)
    indices = plan.get("indices")
    indptr = plan.get("indptr")
    if not isinstance(indices, list) or any(not isinstance(value, int) for value in indices):
        raise ValueError("PP plan.indices 必须是 int 列表")
    if not isinstance(indptr, list) or len(indptr) != request_count + 1:
        raise ValueError("PP plan.indptr 长度必须是请求数 + 1")
    if any(not isinstance(value, int) or value < 0 for value in indptr):
        raise ValueError("PP plan.indptr 必须是非负 int 列表")
    if indptr[0] != 0 or indptr[-1] != len(indices):
        raise ValueError("PP plan.indptr 必须从 0 开始并以 indices 长度结束")
    if any(indptr[index] >= indptr[index + 1] for index in range(len(indptr) - 1)):
        raise ValueError("PP plan.indptr 必须严格递增")
    return widths


def validate_forward(plan, hidden_shape, hidden_dtype, slots_shape, slots_dtype,
                     lens_shape, lens_dtype, hidden_size, index_topk):
    rows = len(plan.get("tokens", []))
    validate_plan(plan, rows)
    if tuple(hidden_shape) != (rows, hidden_size):
        raise ValueError(f"PP hidden shape {tuple(hidden_shape)} 期望 {(rows, hidden_size)}")
    if hidden_dtype != "bf16":
        raise ValueError(f"PP hidden dtype {hidden_dtype} 期望 bf16")
    if tuple(slots_shape) != (rows, index_topk):
        raise ValueError(f"PP slots shape {tuple(slots_shape)} 期望 {(rows, index_topk)}")
    if slots_dtype != "int32":
        raise ValueError(f"PP slots dtype {slots_dtype} 期望 int32")
    if tuple(lens_shape) != (rows,):
        raise ValueError(f"PP lens shape {tuple(lens_shape)} 期望 {(rows,)}")
    if lens_dtype != "int32":
        raise ValueError(f"PP lens dtype {lens_dtype} 期望 int32")


def validate_sample_reply(plan, tokens, next_drafts):
    widths = validate_plan(plan, len(plan.get("tokens", [])))
    expected = sum(widths)
    if len(tokens) != expected:
        raise ValueError(f"PP sample tokens 长度 {len(tokens)} 期望 {expected}")
    offset = 0
    for width in widths:
        group = tokens[offset:offset + width]
        if group[0] < 0:
            raise ValueError("PP sample 每个请求的首 token 不能空缺")
        padding = False
        for token in group:
            if token < -1:
                raise ValueError(f"PP sample token {token} 非法")
            if token == -1:
                padding = True
            elif padding:
                raise ValueError("PP sample 的 -1 padding 之后不能出现有效 token")
        offset += width
    if plan.get("speculative_widths"):
        if len(next_drafts) != len(widths):
            raise ValueError("PP next_drafts 数量必须等于采样请求数")
        draft_widths = {len(row) for row in next_drafts}
        if len(draft_widths) > 1:
            raise ValueError("PP next_drafts 每行宽度必须一致")
    elif next_drafts:
        raise ValueError("非 MTP 计划的 next_drafts 必须为空")
