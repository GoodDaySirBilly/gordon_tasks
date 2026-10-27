#include <stdio.h>
#include "my_msb.h"

int main() {
    unsigned examples[] = {0, 1, 2, 3, 4, 7, 8, 1023, 1024, 1025, 65536, 2147483648U};
    unsigned size = sizeof(examples) / sizeof(examples[0]);

    for (unsigned i = 0; i < size; ++i) {
        int result = find_msb_double(examples[i]);
        printf("Input: %10u | MSB Position: %02d\n", examples[i], result);
    }

    return 0;
}
