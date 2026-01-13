#ifndef DWS_CONV_H
#define DWS_CONV_H

void pw_conv(int in_dim[3], int fil_dim[2], int out_dim[3], 
               int inp[in_dim[0]][in_dim[1]][in_dim[2]], 
               const int fil[fil_dim[0]][fil_dim[1]], 
               const int bias[fil_dim[0]], 
               int out[out_dim[0]][out_dim[1]][out_dim[2]], 
               int strides)
{
    int i, j, k, m, res, str1, str2;
    
    for (i = 0; i < out_dim[2]; i++) {           // output depth
        str1 = -strides;
        for (j = 0; j < out_dim[0]; j++) {       // output height
            str1 += strides;
            str2 = -strides;
            for (k = 0; k < out_dim[1]; k++) {   // output width
                res = bias[i];
                str2 += strides;
                if (str1 < in_dim[0] && str1 >= 0 && str2 >= 0 && str2 < in_dim[1]) { 
                    for (m = 0; m < fil_dim[1]; m++) {   // filter depth
                        res += inp[str1][str2][m] * fil[i][m];
                    }
                }
                
                // INT8 clipping
                if (res < -128) res = -128;
                if (res > 127) res = 127;
                
                out[j][k][i] = res;
            }
        }
    }
}

#endif  /* DWS_CONV_H */