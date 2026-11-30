from agent_infer.kernels.glm53_paged_mqa_meta import (
    logical_topk_to_slots,
    map_topk_to_slots,
    plan_block_table,
    visible_slots,
)


def expand_pages(page_ids, page_size):
    return [page * page_size + offset for page in page_ids for offset in range(page_size)]


def check_noncontiguous_multi_request():
    page = 4
    request_pages = [[7, 2, 5], [1, 6], [4]]
    pack_slots = []
    for pages in request_pages:
        pack_slots.extend(expand_pages(pages, page))
    # 请求 0 是 prefill 三行，请求 1 是 target-verify 两行，请求 2 是单行 decode。
    ks = [0, 0, 0, 12, 12, 20]
    ke = [1, 2, 9, 17, 18, 21]
    block_table, lengths, max_pages = plan_block_table(ks, ke, pack_slots, page)
    assert lengths == [1, 2, 9, 5, 6, 1]
    assert max_pages == 3
    assert block_table == [
        [7, 0, 0],
        [7, 0, 0],
        [7, 2, 5],
        [1, 6, 0],
        [1, 6, 0],
        [4, 0, 0],
    ]
    raw = [[0, -1], [0, 1], [0, 4, 8, 9, -1], [0, 4], [4, 5], [0]]
    got = map_topk_to_slots(raw, block_table, page)
    expected = [
        [28, -1],
        [28, 29],
        [28, 8, 20, 21, -1],
        [4, 24],
        [24, 25],
        [16],
    ]
    assert got == expected, (got, expected)
    direct = logical_topk_to_slots([[0, 4, 8, 9, -1]], [0], pack_slots)
    assert direct == [[28, 8, 20, 21, -1]]
    assert visible_slots([12], [18], pack_slots) == [[4, 5, 6, 7, 24, 25]]


def check_mtp_draft_ks_offset():
    page = 4
    pack_slots = expand_pages([7, 2, 5], page) + expand_pages([1, 6], page)
    # MTP draft 的 pack_starts 是整批，但 ks 落在请求 1 的起点 12；页表必须从
    # ks 取页首，而不是从 pack_starts=0 取到请求 0 的页。
    block_table, lengths, max_pages = plan_block_table([12], [19], pack_slots, page)
    assert lengths == [7]
    assert max_pages == 2
    assert block_table == [[1, 6]]
    assert map_topk_to_slots([[0, 4, 7, -1]], block_table, page) == [[4, 24, 27, -1]]


def check_page_size_64_and_errors():
    page = 64
    pack_slots = expand_pages([3, 0, 9], page)
    block_table, lengths, max_pages = plan_block_table([0, 0], [1, 150], pack_slots, page)
    assert lengths == [1, 150]
    assert max_pages == 3
    assert block_table == [[3, 0, 0], [3, 0, 9]]
    assert map_topk_to_slots([[0, 63, 64, 149]], [block_table[1]], page) == [
        [192, 255, 0, 9 * page + 21]]
    try:
        plan_block_table([0], [1], [1], page)
    except ValueError as error:
        assert "未按" in str(error)
    else:
        raise AssertionError("未对齐页首没有报错")
    try:
        plan_block_table([-1], [0], pack_slots, page)
    except ValueError as error:
        assert "ks 为负" in str(error)
    else:
        raise AssertionError("负 ks 没有报错")
    try:
        map_topk_to_slots([[192]], [[3, 0, 9]], page)
    except ValueError as error:
        assert "超出页表宽度" in str(error)
    else:
        raise AssertionError("越界 top-k 没有报错")


def main():
    check_noncontiguous_multi_request()
    check_mtp_draft_ks_offset()
    check_page_size_64_and_errors()
    print("paged MQA 页表：非连续页、多请求、prefill/decode、MTP ks 偏移均通过")


if __name__ == "__main__":
    main()
