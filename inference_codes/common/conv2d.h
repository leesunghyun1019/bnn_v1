#ifndef CONV2D_H
#define CONV2D_H

void conv2(int in_dim[3], int fil_dim[4], int out_dim[3], 
           int inp[in_dim[0]][in_dim[1]][in_dim[2]], 
           const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2]][fil_dim[3]], 
           const int bias[fil_dim[0]], 
           int out[out_dim[0]][out_dim[1]][out_dim[2]], 
           int strides, int pad[4],
           int MV, int SV)
{
    int i, j, k, m, n, p, res, k1, k2, str1, str2;
    
    for (i = 0; i < out_dim[2]; i++) {
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {
            str1 += strides;
            str2 = -pad[2] - strides;
            for (k = 0; k < out_dim[1]; k++) {
                res = bias[i];
                str2 += strides;
                for (p = 0; p < fil_dim[1]; p++) {
                    for (n = 0; n < fil_dim[2]; n++) {
                        k1 = str1 + p; 
                        k2 = str2 + n;
                        if (k1 < in_dim[0] && k1 >= 0 && k2 >= 0 && k2 < in_dim[1]) { 
                            for (m = 0; m < fil_dim[3]; m++) {
                                res += inp[k1][k2][m] * fil[i][p][n][m];
                            }
                        }
                    }
                }
                
                // requantization (MV가 0이 아닐 때만)
                if (MV != 0) {
                    if (SV > 0) {
                        res = (MV * res + (1 << (SV - 1))) >> SV;
                    } else {
                        res = MV * res << (-SV);
                    }
                    
                    // INT8 clipping
                    if (res < -128) res = -128;
                    if (res > 127) res = 127;
                }
                
                out[j][k][i] = res;
            }
        }
    }
}


void bin_conv2(int in_dim[3], int fil_dim[4], int out_dim[3], 
               int inp[in_dim[0]][in_dim[1]][in_dim[2]], 
               const int fil[fil_dim[0]][fil_dim[1]][fil_dim[2]][fil_dim[3]], 
               const int bias[fil_dim[0]], 
               int out[out_dim[0]][out_dim[1]][out_dim[2]], 
               int strides, int pad[4]) 
{
    int i, j, k, m, n, p, res, k1, k2, str1, str2;
    int bin_inp;
    
    for (i = 0; i < out_dim[2]; i++) {
        str1 = -pad[0] - strides;
        for (j = 0; j < out_dim[0]; j++) {
            str1 += strides;
            str2 = -pad[2] - strides;
            for (k = 0; k < out_dim[1]; k++) {
                res = bias[i];
                str2 += strides;
                for (p = 0; p < fil_dim[1]; p++) {
                    for (n = 0; n < fil_dim[2]; n++) {
                        k1 = str1 + p; 
                        k2 = str2 + n;
                        if (k1 < in_dim[0] && k1 >= 0 && k2 >= 0 && k2 < in_dim[1]) { 
                            for (m = 0; m < fil_dim[3]; m++) {
                                // 항상 Sign 적용
                                bin_inp = (inp[k1][k2][m] >= 0) ? 1 : -1;
                                res += bin_inp * fil[i][p][n][m];
                            }
                        }
                    }
                }
                out[j][k][i] = res;
            }
        }
    }
}


void maxpool2(int in_dim[3], int out_dim[3], int inp[in_dim[0]][in_dim[1]][in_dim[2]], int out[out_dim[0]][out_dim[1]][out_dim[2]], int pool_size, int strides) {

	int i, j, m, n, d, max_value, value, k1, k2, str1, str2;

    	for (d = 0; d < out_dim[2]; d++) {
    		str1 = 0;
        	for (i = 0; i < out_dim[0]; i++) {
        		if (i != 0) str1 += strides;
        		str2 = 0;
            		for (j = 0; j < out_dim[1]; j++) {
            			if (j != 0) str2 += strides;
                		max_value = 0;
                		
                		for (m = 0; m < pool_size; m++) {
                    			for (n = 0; n < pool_size; n++) {
                    				k1 = str1 + m;
                    				k2 = str2 + n;
                    				if (k1 >= 0 && k2 >=0 && k1 < in_dim[0] && k2 < in_dim[1]){
                         				value = inp[k1][k2][d];
                        				if (value > max_value) max_value = value;
                        			}
                    			}
                		}
                		out[i][j][d] = max_value;
            		}
        	}
    	}
}

void avgpool2(int in_dim[3], int out_dim[3], int inp[in_dim[0]][in_dim[1]][in_dim[2]], int out[out_dim[0]][out_dim[1]][out_dim[2]], int pool_size, int strides) {

	int i, j, m, n, d, avg_value, value, k1, k2, str1, str2;
	
    	for (d = 0; d < out_dim[2]; d++) {
    		str1 = 0;
        	for (i = 0; i < out_dim[0]; i++) {
        		if (i != 0) str1 += strides;
        		str2 = 0;
            		for (j = 0; j < out_dim[1]; j++) {
            			if (j != 0) str2 += strides;
                		avg_value = 0;

                		for (m = 0; m < pool_size; m++) {
                    			for (n = 0; n < pool_size; n++) {
                    				k1 = str1 + m;
                    				k2 = str2 + n;
                    				if (k1 >= 0 && k2 >=0 && k1 < in_dim[0] && k2 < in_dim[1]){
                         				value = inp[k1][k2][d];
                          				avg_value += value;
                        			}
                    			}
                		}
                		avg_value = avg_value / (pool_size * pool_size);
                		out[i][j][d] = avg_value;
            		}
        	}
    	}
}


void AdaptiveAvgPool2D(int in_dim[3],
                       int out_dim[3],
                       int inp[in_dim[0]][in_dim[1]][in_dim[2]],
                       int out[out_dim[0]][out_dim[1]][out_dim[2]],
                       int output_size)
{
    int strides = in_dim[0] / output_size;
    int pool_size = in_dim[0] - (output_size - 1) * strides;
    
    avgpool2(in_dim, out_dim, inp, out, pool_size, strides);
}


void flatten(int in_dim[3], int inp[in_dim[0]][in_dim[1]][in_dim[2]], int out[]){

	int index = 0;
	for (int i = 0; i < in_dim[2]; i++){
		for(int j = 0; j < in_dim[0]; j++){
			for(int k = 0; k < in_dim[1]; k++){
				out[index++] = inp[j][k][i];
			}
		}
	}
}

void Add_Requant(int dim[3],
                 int conv_out[dim[0]][dim[1]][dim[2]],
                 int shortcut[dim[0]][dim[1]][dim[2]],
                 int out[dim[0]][dim[1]][dim[2]],
                 int M_conv, int shift_conv,
                 int M_short, int shift_short)
{
    int h, w, c, conv_rescaled, short_rescaled, sum;
    
    for (h = 0; h < dim[0]; h++) {
        for (w = 0; w < dim[1]; w++) {
            for (c = 0; c < dim[2]; c++) {
                // shift가 양수: right shift, 음수: left shift
                if (shift_conv > 0) {
                    conv_rescaled = (M_conv * conv_out[h][w][c] + (1 << (shift_conv - 1))) >> shift_conv;
                } else {
                    conv_rescaled = M_conv * conv_out[h][w][c] << (-shift_conv);
                }
                
                if (shift_short > 0) {
                    short_rescaled = (M_short * shortcut[h][w][c] + (1 << (shift_short - 1))) >> shift_short;
                } else {
                    short_rescaled = M_short * shortcut[h][w][c] << (-shift_short);
                }
                
                sum = conv_rescaled + short_rescaled;
                
                if (sum < -128) sum = -128;
                if (sum > 127) sum = 127;
                
                out[h][w][c] = sum;
            }
        }
    }
}

// void Add_Requant(int dim[3],
//                  int conv_out[dim[0]][dim[1]][dim[2]],
//                  int shortcut[dim[0]][dim[1]][dim[2]],
//                  int out[dim[0]][dim[1]][dim[2]],
//                  int M_conv, int shift_conv,
//                  int M_short, int shift_short)
// {
//     int h, w, c, conv_rescaled, short_rescaled, sum;
    
//     for (h = 0; h < dim[0]; h++) {
//         for (w = 0; w < dim[1]; w++) {
//             for (c = 0; c < dim[2]; c++) {
//                 conv_rescaled = (M_conv * conv_out[h][w][c] + (1 << (shift_conv - 1))) >> shift_conv;
//                 short_rescaled = (M_short * shortcut[h][w][c] + (1 << (shift_short - 1))) >> shift_short;
                
//                 sum = conv_rescaled + short_rescaled;
                
//                 if (sum < -128) sum = -128;
//                 if (sum > 127) sum = 127;
                
//                 out[h][w][c] = sum;
//             }
//         }
//     }
// }


#endif  /* CONV2D_H */