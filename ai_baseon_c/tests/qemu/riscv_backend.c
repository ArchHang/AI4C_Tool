/**
 * @file riscv_backend.c
 * @brief 将库的独立点积测试接入 QEMU virt 裸机串口，不修改测试用例或参考算法。
 */

#include <stdio.h>

extern void qemu_write(const char *text);
extern int main(void);

/* newlib 的输出未必以零结尾，逐字节转交终端以免越过本次写入的边界。 */
int _write(int fd, const char *data, int count)
{
    char text[2] = {0};

    (void)fd;
    for (int i = 0; i < count; i++) {
        text[0] = data[i];
        qemu_write(text);
    }

    return count;
}

/* 在启动代码退出前提交标准输出，主机同时核对退出码和完整的测试计数。 */
int run_models(void)
{
    const int status = main();

    (void)fflush(stdout);

    return status;
}
