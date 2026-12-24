/* Mirai 0.5.2 never reuses or frees arena chunks left behind by a returned
   function, so a long-lived host leaks every call's buffers. No array in mgpu
   outlives a call, so at the start of a call every chunk after the current one
   is dead. The layout mirrors rt_arena_chunk in Mirai's runtime: re-check it
   when upgrading Mirai. */
#include <stdlib.h>

typedef struct chunk { struct chunk *next; size_t cap, used; } chunk;
extern _Thread_local chunk *rt_arena_current;

int mgpu_trim(void) {
    if (!rt_arena_current) return 0;
    chunk *c = rt_arena_current->next;
    rt_arena_current->next = NULL;
    while (c) { chunk *n = c->next; free(c); c = n; }
    return 0;
}
