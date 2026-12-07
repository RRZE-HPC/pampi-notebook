// Memory measurement helper for the shared-memory exercise.
// memory_mib() returns the private memory of the calling process in MiB, i.e., without memory
// shared with other processes - such as a shared-memory window, once other processes access it:
//   Linux: Private_Clean + Private_Dirty from /proc/self/smaps_rollup,
//   macOS: the physical footprint, which does not include shared memory segments.
// Returns -1 if the information is not available.
// Note: getrusage() is no alternative - ru_maxrss counts shared pages in every process.
#include <stdio.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

static double memory_mib(void) {
#if defined(__APPLE__)
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS)
        return -1.0;
    return info.phys_footprint / 1048576.0;
#elif defined(__linux__)
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f)
        return -1.0;
    char line[256];
    double kib = 0.0, value;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "Private_Clean: %lf kB", &value) == 1 || sscanf(line, "Private_Dirty: %lf kB", &value) == 1)
            kib += value;
    fclose(f);
    return kib / 1024.0;
#else
    return -1.0;
#endif
}
