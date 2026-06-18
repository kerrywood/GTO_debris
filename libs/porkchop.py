import pandas as pd
import numpy as np
from libs import universal


MIN_T = 10/86400.

def doPorkchop( A, B, ephemeris, DVLIMIT=1 ):
    dA = ephemeris[A]
    dB = ephemeris[B]

    output = []
    N = dA.shape[0]
    for SV1 in dA:
        print('{}                            '.format( SV1[0] ) , end='\r')
        for SV2 in dB:
            t1       = SV1[0]  # julian date
            t2       = SV2[0]
            if t2 - t1 < MIN_T: continue
            P1,V1 = SV1[1:4], SV1[4:7]
            P2,V2 = SV2[1:4], SV2[4:7]
            tof      = (t2-t1) * 86400
            # universal_iod( 3.986e5, np.array([7000,0,1]), np.array([7000,10,1]) ,1 )
            try: lv1,lv2 = universal.universal_iod( 3.986e5, P1, P2, tof )
            except Exception as e:
                print(e)
                continue
            dv    = np.linalg.norm( lv1 - V1 )
            if dv < DVLIMIT:
                output.append( (t1,t2,P1,lv1, dv) )
    rv = pd.DataFrame( output, columns=['depart','arrive','pos1','vel1','dv'] )
    rv['source'] = A
    rv['target'] = B
    print('Finished {} {}'.format( A,B ))
    return rv

def doPorkChopJob( args ):
    A, B, ephemeris = args
    return doPorkchop( A,B,ephemeris )
