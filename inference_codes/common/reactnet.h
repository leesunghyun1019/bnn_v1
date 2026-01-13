#ifndef REACTMET_H
#define REACTMET_H

void PReLU(int dim[3],
           int inp[dim[0]][dim[1]][dim[2]],
           const int alpha_multiplier[dim[2]],
           const int alpha_shift[dim[2]],
           int MV, int SV,
           int out[dim[0]][dim[1]][dim[2]])
{
    int h, w, c, val, result;
    
    for (h = 0; h < dim[0]; h++) {
        for (w = 0; w < dim[1]; w++) {
            for (c = 0; c < dim[2]; c++) {
                if (inp[h][w][c] > 0) {
                    val = inp[h][w][c];
                } else {
                    // alpha_shift 처리
                    if (alpha_shift[c] > 0) {
                        val = (alpha_multiplier[c] * inp[h][w][c] + (1 << (alpha_shift[c] - 1))) >> alpha_shift[c];
                    } else {
                        val = alpha_multiplier[c] * inp[h][w][c] << (-alpha_shift[c]);
                    }
                }
                
                // MV/SV 처리
                if (SV > 0) {
                    result = (MV * val + (1 << (SV - 1))) >> SV;
                } else {
                    result = MV * val << (-SV);
                }

                // INT8 clipping
                if (result < -128) result = -128;
                if (result > 127) result = 127;

                out[h][w][c] = result;
            }
        }
    }
}

// void PReLU(int dim[3],
//            int inp[dim[0]][dim[1]][dim[2]],
//            const int alpha_multiplier[dim[2]],
//            const int alpha_shift[dim[2]],
//            int MV, int SV,
//            int out[dim[0]][dim[1]][dim[2]])
// {
//     int h, w, c, val, result;
    
//     for (h = 0; h < dim[0]; h++) {
//         for (w = 0; w < dim[1]; w++) {
//             for (c = 0; c < dim[2]; c++) {
//                 if (inp[h][w][c] > 0) {
//                     val = inp[h][w][c];
//                 } else {
//                     val = (alpha_multiplier[c] * inp[h][w][c] + (1 << (alpha_shift[c] - 1))) >> alpha_shift[c];
//                 }
//                 // M값 적용 (scale 변환: add_scale → int8_act_scale)
//                 result = (MV * val + (1 << (SV - 1))) >> SV;

//                 // INT8 clipping
//                 if (result < -128) result = -128;
//                 if (result > 127) result = 127;

//                 out[h][w][c] = result;
//             }
//         }
//     }
// }

void LearnableBias_Add(int dim[3],
                       int inp[dim[0]][dim[1]][dim[2]],
                       const int bias[dim[2]],
                       int out[dim[0]][dim[1]][dim[2]])
{
    int h, w, c;
    
    for (h = 0; h < dim[0]; h++) {
        for (w = 0; w < dim[1]; w++) {
            for (c = 0; c < dim[2]; c++) {
                out[h][w][c] = inp[h][w][c] + bias[c];
            }
        }
    }
}


#endif /* REACTMET_H */