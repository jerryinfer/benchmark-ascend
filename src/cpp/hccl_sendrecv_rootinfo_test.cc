#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cstdint>
#include <hccl/hccl.h>
#include <hccl/hccl_types.h>
#include "hccl_sendrecv_rootinfo_test.h"
#include "hccl_opbase_rootinfo_base.h"
#include "hccl_check_buf_init.h"

using namespace hccl;

HcclTest* hccl::init_opbase_ptr(HcclTest* opbase)
{
    opbase = new HcclOpBaseSendRecvTest();
    return opbase;
}

void hccl::delete_opbase_ptr(HcclTest*& opbase)
{
    delete opbase;
    opbase = nullptr;
}

namespace hccl {

HcclOpBaseSendRecvTest::HcclOpBaseSendRecvTest() : HcclOpBaseTest()
{
    host_buf = nullptr;
    recv_buff_temp = nullptr;
    check_buf = nullptr;
    send_buff = nullptr;
    recv_buff = nullptr;
}

HcclOpBaseSendRecvTest::~HcclOpBaseSendRecvTest() {}

int HcclOpBaseSendRecvTest::init_buf_val()
{
    ACLCHECK(aclrtMallocHost((void**)&check_buf, malloc_kSize));
    hccl_host_buf_init((char*)check_buf, data->count, dtype, val);
    return 0;
}

int HcclOpBaseSendRecvTest::check_buf_result()
{
    ACLCHECK(aclrtMallocHost((void**)&recv_buff_temp, malloc_kSize));
    ACLCHECK(
        aclrtMemcpy((void*)recv_buff_temp, malloc_kSize, (void*)recv_buff, malloc_kSize, ACL_MEMCPY_DEVICE_TO_HOST));

    int ret = 0;
    switch (dtype) {
        case HCCL_DATA_TYPE_FP32:
            ret = check_buf_result_float((char*)recv_buff_temp, (char*)check_buf, data->count, check);
            break;
        case HCCL_DATA_TYPE_INT8:
        case HCCL_DATA_TYPE_UINT8:
        case HCCL_DATA_TYPE_HIF8:
        case HCCL_DATA_TYPE_FP8E4M3:
        case HCCL_DATA_TYPE_FP8E5M2:
        case HCCL_DATA_TYPE_FP8E8M0:
            ret = check_buf_result_int8((char*)recv_buff_temp, (char*)check_buf, data->count, check);
            break;
        case HCCL_DATA_TYPE_INT32:
        case HCCL_DATA_TYPE_UINT32:
            ret = check_buf_result_int32((char*)recv_buff_temp, (char*)check_buf, data->count, check);
            break;
        case HCCL_DATA_TYPE_FP16:
        case HCCL_DATA_TYPE_INT16:
        case HCCL_DATA_TYPE_UINT16:
        case HCCL_DATA_TYPE_BFP16:
            ret = check_buf_result_half((char*)recv_buff_temp, (char*)check_buf, data->count, check);
            break;
        case HCCL_DATA_TYPE_INT64:
        case HCCL_DATA_TYPE_UINT64:
        case HCCL_DATA_TYPE_FP64:
            ret = check_buf_result_int64((char*)recv_buff_temp, (char*)check_buf, data->count, check);
            break;
        default:
            ret++;
            printf("no match datatype\n");
            break;
    }
    if (ret != 0) {
        check_err++;
    }
    return 0;
}

void HcclOpBaseSendRecvTest::cal_execution_time(float time)
{
    double total_time_us = time * 1000.0;
    double average_time_us = total_time_us / iters;
    double algorithm_bandwith_GBytes_s = malloc_kSize / average_time_us * B_US_TO_GB_S;
    print_execution_time(average_time_us, algorithm_bandwith_GBytes_s);
}

size_t HcclOpBaseSendRecvTest::init_malloc_Ksize_by_data()
{
    return data->count * data->type_size;
}

void HcclOpBaseSendRecvTest::init_send_recv_size_by_data(size_t& send_bytes, size_t& recv_bytes)
{
    send_bytes = malloc_kSize;
    recv_bytes = malloc_kSize;
}

int HcclOpBaseSendRecvTest::run_sendrecv_once(uint32_t peer_rank, bool use_p2p_fallback)
{
    if (!use_p2p_fallback) {
        HcclSendRecvItem items[2];
        items[0].sendRecvType = HCCL_SEND;
        items[0].buf = (void*)send_buff;
        items[0].count = data->count;
        items[0].dataType = (HcclDataType)dtype;
        items[0].remoteRank = peer_rank;

        items[1].sendRecvType = HCCL_RECV;
        items[1].buf = (void*)recv_buff;
        items[1].count = data->count;
        items[1].dataType = (HcclDataType)dtype;
        items[1].remoteRank = peer_rank;

        HCCLCHECK(HcclBatchSendRecv(items, 2, hccl_comm, stream));
    } else {
        if ((int)rank_id < (int)peer_rank) {
            HCCLCHECK(HcclSend((void*)send_buff, data->count, (HcclDataType)dtype, peer_rank, hccl_comm, stream));
            HCCLCHECK(HcclRecv((void*)recv_buff, data->count, (HcclDataType)dtype, peer_rank, hccl_comm, stream));
        } else {
            HCCLCHECK(HcclRecv((void*)recv_buff, data->count, (HcclDataType)dtype, peer_rank, hccl_comm, stream));
            HCCLCHECK(HcclSend((void*)send_buff, data->count, (HcclDataType)dtype, peer_rank, hccl_comm, stream));
        }
    }
    return 0;
}

int HcclOpBaseSendRecvTest::hccl_op_base_test()
{
    if (rank_size < 2 || (rank_size % 2) != 0) {
        if (rank_id == root_rank) {
            printf("Error: sendrecv_test requires an even rank_size >= 2, got %d\n", rank_size);
        }
        return -1;
    }

    is_data_overflow();

    uint32_t peer_rank = static_cast<uint32_t>((rank_id + (rank_size / 2)) % rank_size);
    const char* mode_env = getenv("HCCL_SENDRECV_MODE");
    bool use_p2p = (mode_env != nullptr && strcmp(mode_env, "p2p") == 0);

    ACLCHECK(aclrtMallocHost((void**)&host_buf, malloc_kSize));
    hccl_host_buf_init((char*)host_buf, data->count, dtype, val);
    ACLCHECK(aclrtMemcpy((void*)send_buff, malloc_kSize, (void*)host_buf, malloc_kSize, ACL_MEMCPY_HOST_TO_DEVICE));

    if (check >= 1) {
        ACLCHECK(init_buf_val());
    }

    ACLCHECK(start_profile_device_time_if_needed(16 * 1024 * 1024));

    for (int j = 0; j < warmup_iters; ++j) {
        if (run_sendrecv_once(peer_rank, use_p2p) != 0) {
            return -1;
        }
    }

    ACLCHECK(aclrtRecordEvent(start_event, stream));
    for (int i = 0; i < iters; ++i) {
        if (run_sendrecv_once(peer_rank, use_p2p) != 0) {
            return -1;
        }
    }
    ACLCHECK(aclrtRecordEvent(end_event, stream));
    ACLCHECK(end_profile_device_time_if_needed(16 * 1024 * 1024));
    ACLCHECK(aclrtSynchronizeStream(stream));

    float time = 0.0f;
    ACLCHECK(aclrtEventElapsedTime(&time, start_event, end_event));

    if (check >= 1) {
        if (iters || warmup_iters) {
            ACLCHECK(aclrtMemset((void*)recv_buff, malloc_kSize, 0, malloc_kSize));
            if (run_sendrecv_once(peer_rank, use_p2p) != 0) {
                return -1;
            }
            ACLCHECK(aclrtSynchronizeStream(stream));
        }
        ACLCHECK(check_buf_result());
    }

    cal_execution_time(time);
    return 0;
}

void HcclOpBaseSendRecvTest::is_data_overflow()
{
    return;
}

} // namespace hccl
