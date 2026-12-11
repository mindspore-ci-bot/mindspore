/* Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/* Test-only interposition. Never changes the production queue implementation.
 * Stop a forbidden submission BEFORE it can corrupt a single-producer queue.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static _Thread_local int is_constructor = 0;
static _Atomic uint64_t allowed_pushes = 0;
static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;
static void (*original_push)(void *, const void *);

void detached_audit_mark_constructor(void) { is_constructor = 1; }
uint64_t detached_audit_allowed_pushes(void) { return atomic_load(&allowed_pushes); }

static void resolve_push(void) {
  original_push = dlsym(RTLD_NEXT, "_ZN9mindspore7runtime11AsyncRQueue4PushERKSt10shared_ptrINS0_9AsyncTaskEE");
  if (!original_push) {
    const char *path = getenv("DETACHED_QUEUE_RUNTIME_LIBRARY");
    void *runtime = path ? dlopen(path, RTLD_NOW | RTLD_NOLOAD) : NULL;
    if (runtime) {
      original_push = dlsym(runtime, "_ZN9mindspore7runtime11AsyncRQueue4PushERKSt10shared_ptrINS0_9AsyncTaskEE");
    }
  }
  if (!original_push) _exit(87);
}

void audited_push(void *queue, const void *task) __asm__(
  "_ZN9mindspore7runtime11AsyncRQueue4PushERKSt10shared_ptrINS0_9AsyncTaskEE");

void audited_push(void *queue, const void *task) {
  pthread_once(&resolve_once, resolve_push);
  if (is_constructor) {
    void *frames[30];
    const char message[] = "FORBIDDEN_CONSTRUCTOR_QUEUE_PUSH\n";
    write(STDERR_FILENO, message, sizeof(message) - 1);
    int count = backtrace(frames, 30);
    backtrace_symbols_fd(frames, count, STDERR_FILENO);
    _exit(86);
  }
  atomic_fetch_add(&allowed_pushes, 1);
  original_push(queue, task);
}
