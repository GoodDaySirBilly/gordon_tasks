#include <stdio.h>
#include <math.h>

#define get_sign(x)     (unsigned)(((x) & 0x80000000) >> 31)
#define get_exp(x)      (unsigned)(((x) & 0x7F800000) >> 23)
#define get_mantissa(x) (unsigned)(((x) & 0x007FFFFF))

union FloatAsInt {
    float f;
    unsigned i;
};

struct float_bits {
    float number;
    unsigned sign;
    unsigned exp;
    unsigned mantissa;
};

void look_in_float(float x, struct float_bits* result) {

    union FloatAsInt a;
    a.f = x;

    result->number = x;
    result->sign = get_sign(a.i);
    result->exp = get_exp(a.i);
    result->mantissa = get_mantissa(a.i);
}

int main(){

    struct float_bits examples[9];

    look_in_float(1.0f,  &examples[0]);
    look_in_float(-1.0f, &examples[1]);
    look_in_float(2.0f,  &examples[2]);
    look_in_float(0.5f,  &examples[3]);
    look_in_float(3.0f,  &examples[4]);
    look_in_float(10.0f, &examples[5]);
    look_in_float(1e3f,  &examples[6]);
    look_in_float((float)M_PI,  &examples[7]);
    look_in_float((float)M_E,   &examples[8]);

    for(unsigned i = 0; i < 9; ++i){
        printf(
            "Struct of %09.4f in float32 is - "
            "Sign: 0x%d | Exponent: 0x%2x | mantissa: 0x%06x\n",
            examples[i].number, examples[i].sign, 
            examples[i].exp, examples[i].mantissa
        );
    }

}