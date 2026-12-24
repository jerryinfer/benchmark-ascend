#ifndef __HCCL_SENDRECV_ROOTINFO_TEST_H_
#define __HCCL_SENDRECV_ROOTINFO_TEST_H_
#include "hccl_test_common.h"
#include "mpi.h"
#include "hccl_check_common.h"
#include "hccl_opbase_rootinfo_base.h"

namespace hccl {
class HcclOpBaseSendRecvTest : public HcclOpBaseTest {
public:
    HcclOpBaseSendRecvTest();
    virtual ~HcclOpBaseSendRecvTest();
    virtual int hccl_op_base_test() override;
    void is_data_overflow() override;

protected:
    size_t init_malloc_Ksize_by_data() override;
    void init_send_recv_size_by_data(size_t& send_bytes, size_t& recv_bytes) override;

private:
    int init_buf_val() override;
    int check_buf_result() override;
    int run_sendrecv_once(uint32_t peer_rank, bool use_p2p_fallback);
    void cal_execution_time(float time);
};
} // namespace hccl
#endif
