import numpy as np
from sgp4.propagation import sgp4 as sgprop

def generateEph( row, jdates ):
    t_date = [ ( X-row['tle_jdsatepoch'] ) * 1440 for X in jdates ]
    def propToOffset( M ) :
        return np.hstack(sgprop( row['tleo'], M ) )
    tv = np.vstack( [ propToOffset(X) for X in t_date ] )
    return np.hstack( (jdates[:,np.newaxis], tv) )

def generateEphJob( args ):
    row, jdates = args
    return row['satNo'], generateEph( row, jdates )