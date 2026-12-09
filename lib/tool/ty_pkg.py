# ==================== Packages ====================
# Standard library
import os
from datetime import timedelta
from math import asin, atan2, cos, degrees, radians, sin

# Third-party
import numpy as np
from numba import jit, njit
from scipy.ndimage import label, maximum_filter, minimum_filter
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.linalg import factorized
from sklearn.neighbors import BallTree
# ==================================================


pangu_dir = r'./pangu'


pres_list = ['1000','925','850','700','600','500','400','300','250','200','150','100','50']

# function that sets the lat/lon range
def latlon_extent(lon_min, lon_max, lat_min, lat_max, part = 'y'):    
    # lon_min, lon_max = lon_min, lon_max  
    if part == 'y':
        lat_indices = np.arange(lat_min, lat_max+0.1, 0.25)[::-1]
        lon_indices = np.arange(lon_min, lon_max+0.1, 0.25)
    else:
        lat_indices = np.linspace(90, -90, 721)
        lon_indices = np.concatenate((np.linspace(0, 180, 721), np.linspace(-180, 0, 721)[1:-1]),axis=0)
    # convert the lat/lon range to row and column indices of the data
    lat_start = np.argmin(np.abs(lat_indices - lat_max)) 
    lat_end = np.argmin(np.abs(lat_indices - lat_min))
    lon_start = np.argmin(np.abs(lon_indices - lon_min))
    lon_end = np.argmin(np.abs(lon_indices - lon_max))
    latlon_ratio = (lon_max-lon_min)/(lat_max-lat_min)
    extent=[lon_min, lon_max, lat_min, lat_max]
    return lat_indices, lat_start, lat_end, lon_indices, lon_start, lon_end, extent, latlon_ratio


@jit(nopython=True)
def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance in kilometers between two points 
    on the earth (specified in decimal degrees) using Taylor expansion for sine and cosine calculations
    """
    # convert decimal degrees to radians 
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    # haversine formula approximation with Taylor expansions
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    sin_dlat2 = (dlat/2) - (dlat**3)/48  # Taylor expansion for sin(dlat/2)
    sin_dlon2 = (dlon/2) - (dlon**3)/48  # Taylor expansion for sin(dlon/2)
    cos_lat1 = 1 - (lat1**2)/2 + (lat1**4)/24  # Taylor expansion for cos(lat1)
    cos_lat2 = 1 - (lat2**2)/2 + (lat2**4)/24  # Taylor expansion for cos(lat2)
    a = sin_dlat2**2 + cos_lat1 * cos_lat2 * sin_dlon2**2
    c = 2 * np.arcsin(np.sqrt(a)) 
    r = 6371 # Radius of earth in kilometers. Use 3956 for miles
    return c * r

# class holding the output meteorological fields
class Met:
    def __init__(self, output_data_dir, predict_interval, surface_dict, upper_dict, lat_start, lat_end, lon_start, lon_end, lat_grid, lon_grid, input_sign = 'n',
                 pres_list = ['1000','925','850','700','600','500','400','300','250','200','150','100','50']):
        if input_sign =='n':
            self.surface = np.load(os.path.join(output_data_dir, rf'surface/{predict_interval}h.npy')).astype(np.float32)
            self.upper = np.load(os.path.join(output_data_dir, rf'upper/{predict_interval}h.npy')).astype(np.float32)
        else:
            self.surface = np.load(os.path.join(output_data_dir, 'surface.npy')).astype(np.float32)
            self.upper = np.load(os.path.join(output_data_dir, 'upper.npy')).astype(np.float32)
            
        self.surface_dict = surface_dict
        self.upper_dict = upper_dict
        self.lat_start = lat_start
        self.lat_end = lat_end
        self.lat_grid = lat_grid
        self.lon_start = lon_start
        self.lon_end = lon_end
        self.lon_grid = lon_grid
        self.pres_list = pres_list
    
    @staticmethod
    def data_unit(data, name):
        if name == 'MSLP':
            data /= 100
        elif name == 'z':
            data /= 9.80665
        elif name == 'q':
            data *= 1000
        
        return data

    @staticmethod
    def calculate_derivative(data, axis):
        """
        Central difference derivative using numpy gradient
        axis = 0 → latitude
        axis = 1 → longitude
        """
        return np.gradient(data, axis=axis)
    
    
    
    def met_data(self, data, level='sf'):
        level = str(level)
        if level == 'sf':
            result = self.surface[self.surface_dict[data], self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            return Met.data_unit(result, data)
        
        elif level == 'all':
            result = self.upper[self.upper_dict[data],  :  ,self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1].copy()
            return Met.data_unit(result, data)
        
        else:
            pres   = self.pres_list.index(level)
            result = self.upper[self.upper_dict[data], pres, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1].copy()
            return Met.data_unit(result, data)
        
    
    def wind_speed(self, level='sf'):
        level = str(level)
        if level == 'sf':
            u = self.surface[self.surface_dict['U10'], self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            v = self.surface[self.surface_dict['V10'], self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
        
        elif level == 'all':
            u = self.upper[self.upper_dict['u'], :, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            v = self.upper[self.upper_dict['v'], :, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
       
        else:
            pres = self.pres_list.index(level)
            u = self.upper[self.upper_dict['u'], pres, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            v = self.upper[self.upper_dict['v'], pres, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
        
        return np.sqrt(u**2 + v**2)

    def vorticity(self, level = 'sf'):
        level = str(level)
        if level == 'sf':
            u = self.surface[self.surface_dict['U10'], self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            v = self.surface[self.surface_dict['V10'], self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]

        else:
            pres = self.pres_list.index(level)  # assuming pres_list is defined with pressure levels
            u = self.upper[self.upper_dict['u'], pres, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            v = self.upper[self.upper_dict['v'], pres, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
        
        earth_radius = 6371e3  # meters
        deg_to_rad = np.pi / 180

        # Pre-calculate deltas for longitude and latitude
        delta_lon = 0.25 * deg_to_rad * earth_radius * np.cos(self.lat_grid * deg_to_rad)
        delta_lat = 0.25 * deg_to_rad * earth_radius * np.ones_like(self.lat_grid)

        # Calculate derivatives
        # print(v.shape, delta_lon.shape)
        dv_dx = self.calculate_derivative(v, 1) / delta_lon
        # Multiply by -1 to account for reverse latitude indexing
        du_dy = -self.calculate_derivative(u, 0) / delta_lat

        # Calculate vorticity
        vort = dv_dx - du_dy
        return vort

    def divergence(self, level = 'sf'):
        level = str(level)
        if level == 'sf':
            u = self.surface[self.surface_dict['U10'], self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            v = self.surface[self.surface_dict['V10'], self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]

        else:
            pres = self.pres_list.index(level)  # assuming pres_list is defined with pressure levels
            u = self.upper[self.upper_dict['u'], pres, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
            v = self.upper[self.upper_dict['v'], pres, self.lat_start:self.lat_end + 1, self.lon_start:self.lon_end + 1]
        
        earth_radius = 6371e3  # meters
        deg_to_rad = np.pi / 180

        # Pre-calculate deltas for longitude and latitude
        delta_lon = 0.25 * deg_to_rad * earth_radius * np.cos(self.lat_grid * deg_to_rad)
        delta_lat = 0.25 * deg_to_rad * earth_radius * np.ones_like(self.lat_grid)

        # Calculate derivatives
        du_dx = self.calculate_derivative(u, 1) / delta_lon
        # Multiply by -1 to account for reverse latitude indexing
        dv_dy = -self.calculate_derivative(v, 0) / delta_lat

        # Calculate divergence
        div = du_dx + dv_dy
        return div

@jit(nopython=True)
def calculate_bearing_position(lat, lon, bearing, distance):
    R = 6371.0  # Earth radius in kilometers
    
    # Convert latitude, longitude, and bearing to radians
    lat = radians(lat)
    lon = radians(lon)
    bearing = radians(bearing)
    
    # Calculate the new latitude
    new_lat = asin(sin(lat) * cos(distance / R) +
                   cos(lat) * sin(distance / R) * cos(bearing))
    
    # Calculate the new longitude
    new_lon = lon + atan2(sin(bearing) * sin(distance / R) * cos(lat),
                          cos(distance / R) - sin(lat) * sin(new_lat))
    
    # Convert the new latitude and longitude back to degrees
    new_lat = degrees(new_lat)
    new_lon = degrees(new_lon)
    
    return new_lat, new_lon     


def _ensure_Nx2(a, dtype=int):
    a = np.asarray(a)
    if a.size == 0:
        return np.empty((0, 2), dtype=dtype)
    if a.ndim == 1:
        # single point or malformed empty -> coerce
        if a.shape[0] == 2:
            return a.reshape(1, 2).astype(dtype)
        else:
            # best-effort: cannot infer pairs -> empty
            return np.empty((0, 2), dtype=dtype)
    return a.astype(dtype)

# around the TC genesis location & around regions with winds of 10 m/s or more
def tc_finder(data, lat_indices, lon_indices, lat_start, lon_start, lat_grid, lon_grid, 
                   z_diff, wind_speed, vort , pred_time, storm_lon, storm_lat, storm_mslp, storm_time, key_time,
                   min_position, current_patience, mask_size=5, init_size=2.5, local_min_size = 5, mslp_z_dis = 250 ,wind_thres=8, vort_thres = 5e-05, wind_vort_field = 250 
                   ,mslp_2hpa = 'n',back_prop = 'n', patience=4, max_step_km=400):
    
    # tc_score = 0
    init_str = storm_time[0]
    mask_size = int(mask_size*4)
    local_min_size = int(local_min_size*4)+1
    
    # if min_position already exists, set last_time_step (last_key) and stop tracking if its type is ex
    if len(min_position)>0:
        mp_time = list(min_position.keys())
        mp_time.sort()
        
        if back_prop == 'n':
            last_key = mp_time[-1]

        else:
            last_key = mp_time[0]
            if pred_time >= last_key:
                return min_position, current_patience
    
        if min_position[last_key]['type'] == 'ex':
            return min_position, current_patience
        
    # find local minima of sea-level pressure
    data_copy = np.copy(data)   # data_copy holds the MSLP field
    filtered_data = minimum_filter(data_copy, size = local_min_size)
    local_minima = data_copy == filtered_data
    minima_labels, num_features = label(local_minima)
    minima_positions = np.array([np.mean(np.where(minima_labels == i), axis=1) for i in range(1, num_features+1)])

    # find local maxima of 200-500 hPa thickness
    z_minima = z_diff == maximum_filter(z_diff, size = local_min_size)
    z_labels, z_num_features = label(z_minima)
    z_positions = np.array([np.mean(np.where(z_labels == i), axis=1) for i in range(1, z_num_features+1)])
    
    
    
    # do not search before the TC genesis time
    if back_prop == 'n':
        if pred_time < init_str:
            return min_position, current_patience
    
    fm_positions = []

    # for each z_position, compute distances to all minima_positions and keep only minima within a given distance
    for z_pos in z_positions:
        for min_pos in minima_positions:
            z_pos_int = [int(z_pos[0]), int(z_pos[1])]
            min_pos_int = [int(min_pos[0]), int(min_pos[1])]

            # compute distance
            distance = haversine_distance(
                lat_grid[z_pos_int[0], z_pos_int[1]], lon_grid[z_pos_int[0], z_pos_int[1]],
                lat_grid[min_pos_int[0], min_pos_int[1]], lon_grid[min_pos_int[0], min_pos_int[1]]
            )

            # condition 1: distance within mslp_z_dis
            if distance <= mslp_z_dis:
                fm_positions.append(min_pos_int)
            # condition 2: add regardless of distance if MSLP is 990 hPa or lower
            # elif data_copy[min_pos_int[0], min_pos_int[1]] <= 990:
            #     fm_positions.append(min_pos_int)
    
    # After distance pairing (may be empty)
    minima_positions = np.unique(fm_positions, axis=0) if fm_positions else np.empty((0,2), int)
    minima_positions = _ensure_Nx2(minima_positions)
    
    EARTH_RADIUS_KM = 6371.0
    wind_radius_km = wind_vort_field  # distance threshold

    # 1) All wind>=thres points (lat/lon)
    wind_mask = wind_speed >= wind_thres
    vort_mask = vort >= vort_thres
    wind_vort_mask = wind_mask & vort_mask
    if minima_positions.shape[0] < 1 or not np.any(wind_vort_mask):
        minima_positions = np.empty((0, 2), dtype=int)
    else:
        wind_lat = lat_grid[wind_vort_mask]
        wind_lon = lon_grid[wind_vort_mask]
        wind_pts_rad = np.deg2rad(np.c_[wind_lat, wind_lon])

        # 2) Build BallTree with haversine metric
        tree = BallTree(wind_pts_rad, metric="haversine")

        # 3) Query nearest wind point for each MSLP minimum
        mins_lat = lat_grid[minima_positions[:, 0], minima_positions[:, 1]]
        mins_lon = lon_grid[minima_positions[:, 0], minima_positions[:, 1]]
        mins_pts_rad = np.deg2rad(np.c_[mins_lat, mins_lon])

        # Haversine distance in radians -> km
        dist_rad, _ = tree.query(mins_pts_rad, k=1)
        dist_km = dist_rad[:, 0] * EARTH_RADIUS_KM

        keep = dist_km <= wind_radius_km
        minima_positions = minima_positions[keep]

    mask = np.zeros_like(data_copy, dtype=bool)

    # Mark minima positions as True
    for pos in minima_positions:
        mask[pos[0], pos[1]] = True

    # Keep only minima positions, set the rest to NaN
    data_copy[~mask] = np.nan

    
    #=======================
    # 1-1. search for the first TC position
    #=======================
    if len(min_position) < 1:
        if pred_time <= key_time + timedelta(days=3):
            hit = (storm_time == pred_time)

            # no reference TC position at this time -> this step cannot be searched
            if not np.any(hit):
                # (a print statement can be added here if desired)
                return min_position, current_patience

            # TC candidates exist at this time, so mask the MSLP field outside their surroundings
            else:
                s_lat = float(storm_lat[hit][0])
                s_lon = float(storm_lon[hit][0])

                data_copy[(lat_grid > (s_lat + init_size)) | (lat_grid < (s_lat - init_size))] = np.nan
                data_copy[(lon_grid > (s_lon + init_size)) | (lon_grid < (s_lon - init_size))] = np.nan
        else:
            # print(pred_time.strftime("%Y/%m/%d/%HUTC"), "No TC genesis.")
            return min_position, current_patience
        
    #========================================
    # 1-2. track the next TC position from the previous TC position
    #========================================
    if min_position:
        last_min_idx = min_position[last_key]['idx']
        
        row_start = max(0, last_min_idx[0] - mask_size)
        row_end = min(data_copy.shape[0], last_min_idx[0] + mask_size + 1)  # +1 because Python slicing excludes the upper bound
        col_start = max(0, last_min_idx[1] - mask_size)
        col_end = min(data_copy.shape[1], last_min_idx[1] + mask_size + 1)
        data_nan_filled = np.full(data_copy.shape, np.nan)
        data_nan_filled[row_start:row_end, col_start:col_end] = data_copy[row_start:row_end, col_start:col_end]
        data_copy = data_nan_filled
        # plt.imshow(data_copy)
        # plt.show()

    
    # skip if all values of data_copy are NaN
    if np.isnan(data_copy).all() and len(min_position) > 0:
        # print(pred_time.strftime("%Y/%m/%d/%HUTC"), "The TC has dissipated.")
        min_position[last_key]['type'] = 'ex'
        return min_position, current_patience


    # find minima in data_copy
    else:
        # keep minima_position only where data_copy is not NaN
        filtered_positions = []
        for pos in minima_positions:
            row, col = int(pos[0]), int(pos[1])

            if not np.isnan(data_copy[row, col]):
                filtered_positions.append((row, col))
        
        if mslp_2hpa == 'y':
            # if back_prop == 'n':
            for min_pos in filtered_positions:
                # print(lat_grid[min_pos[0], min_pos[1]], lon_grid[min_pos[0], min_pos[1]],data[min_pos[0], min_pos[1]])
                for bearing in np.arange(0,360,45):
                    
                    d=500
                    
                    try:
                        new_lat, new_lon = calculate_bearing_position(lat_grid[min_pos[0], min_pos[1]], lon_grid[min_pos[0], min_pos[1]], bearing, d)
                        new_lat = np.round(new_lat / 0.25) * 0.25
                        new_lon = np.round(new_lon / 0.25) * 0.25
                        # print((min_pos[0], min_pos[1]),(new_lat, new_lon))
                        # print(haversine((lat_indices[min_pos[0]], lon_indices[min_pos[1]]),(new_lat, new_lon),unit = 'km'))
                        mslp_diff = data[np.where(lat_indices == new_lat)[0], np.where(lon_indices == new_lon)[0]]-data[min_pos[0], min_pos[1]]
                        
                        # print(new_lat, new_lon, mslp_diff)
                        # ax.scatter(new_lon, new_lat, s=20, c='black')
                    # ignore new positions outside the data domain
                    except IndexError:
                        continue
                    
                    if mslp_diff < 2:
                        filtered_positions.remove(min_pos)
                        break
        
                     
        minima_positions = filtered_positions  

        # reject candidates farther than max_step_km per 6 h from the last fix (default 400 km;
        # set max_step_km=None to disable)
        # (the limit scales with the time since the last fix, e.g. 2*max_step_km after 12 h)
        if max_step_km is not None and len(min_position) > 0:
            hours_since_fix = abs((pred_time - last_key).total_seconds()) / 3600.0
            step_limit = max_step_km * hours_since_fix / 6.0
            minima_positions = [pos for pos in minima_positions
                                if haversine_distance(lat_indices[lat_start + pos[0]], lon_indices[lon_start + pos[1]],
                                                      min_position[last_key]['lat'], min_position[last_key]['lon']) <= step_limit]
        
        # mark as ex if the TC was detected before but not at this time
        if (len(minima_positions) < 1) and (len(min_position)>0):  # after TC dissipation
            # get the waiting count from the previous state (0 if none)
            if current_patience < patience:
                # if still within patience, increase the count and keep the previous position
                current_patience += 1
                # print(f"{pred_time} TC not detected (Patience: {current_patience}/{patience})")
                # if needed, add logic that copies and keeps the previous coordinates
            else:
                # patience exceeded -> dissipation confirmed
                # print(pred_time.strftime("%Y/%m/%d/%HUTC"), "The TC has finally dissipated.")
                min_position[last_key]['type'] = 'ex'

                
        # TC genesis not found yet
        elif (len(minima_positions) < 1) and (len(min_position)<1): 
            pass
        
        # TC existed before and candidates were found
        elif (len(minima_positions) > 0) and (len(min_position)>0):
            dis_pos_list=[]
            
            current_patience = 0 # reset current_patience when the TC is detected
            for pos in minima_positions:

                # print('pos', pos)
                min_index = (pos[0], pos[1])
                min_lat = lat_indices[lat_start + pos[0]]
                min_lon = lon_indices[lon_start + pos[1]]
                min_value = data_copy[pos[0],pos[1]]
                # 1. get the full array size (H: height, W: width)
                h_max, w_max = wind_speed.shape

                # 2. extract center indices
                center_y, center_x = int(pos[0]), int(pos[1])

                # 3. compute the slicing range (clipped to the array bounds)
                y_start = max(0, center_y - 10)
                y_end   = min(h_max, center_y + 10)
                x_start = max(0, center_x - 10)
                x_end   = min(w_max, center_x + 10)

                # 4. slice safely and compute the maximum
                sub_wind = wind_speed[y_start:y_end, x_start:x_end]

                if sub_wind.size > 0:
                    max_wind = np.max(sub_wind)
                else:
                    # handle the edge case of an empty array
                    max_wind = 0.0


                # record the distance from the previous position
                dis = haversine_distance(min_lat, min_lon, min_position[last_key]['lat'], min_position[last_key]['lon'])
                dis_pos_list.append([min_lat, min_lon, min_index, min_value, max_wind, dis])

            # if there are several minima, choose the candidate nearest to the previous position
            best = min(dis_pos_list, key=lambda x: x[5])
            min_lat, min_lon, min_index, min_value, max_wind = best[0], best[1], best[2], best[3], best[4]
            min_position[pred_time] = {'lon': min_lon, 'lat': min_lat, 'idx': min_index, 
                                                                'mslp':  min_value, 'type':'tc', 'max_wind': max_wind}
            if back_prop == 'y':
                min_position[pred_time]['type'] = 'td'

                
        elif (len(minima_positions) > 0) and (len(min_position)<1):
            # print(pred_time.strftime("%Y/%m/%d/%HUTC"), "TC genesis")
            min_index = minima_positions[0]
            min_value = data_copy[int(minima_positions[0][0]),int(minima_positions[0][1])]
            min_lat = lat_indices[lat_start + min_index[0]]
            min_lon = lon_indices[lon_start + min_index[1]]
            # max_wind = np.max(wind_speed[int(minima_positions[0][0])-10:int(minima_positions[0][0])+10,int(minima_positions[0][1])-10:int(minima_positions[0][1])+10])
            # 1. get the full array size (H: height, W: width)
            h_max, w_max = wind_speed.shape

            # 2. extract center indices
            center_y, center_x = int(minima_positions[0][0]), int(minima_positions[0][1])

            # 3. compute the slicing range (clipped to the array bounds)
            y_start = max(0, center_y - 10)
            y_end   = min(h_max, center_y + 10)
            x_start = max(0, center_x - 10)
            x_end   = min(w_max, center_x + 10)

            # 4. slice safely and compute the maximum
            sub_wind = wind_speed[y_start:y_end, x_start:x_end]

            if sub_wind.size > 0:
                max_wind = np.max(sub_wind)
            else:
                # handle the edge case of an empty array
                max_wind = 0.0

            min_position[pred_time] = {'lon': min_lon, 'lat': min_lat, 'idx': min_index, 
                                                                    'mslp':  min_value, 'type':'tc', 'max_wind': max_wind}

            if back_prop == 'y':
                min_position[pred_time]['type'] = 'td'
        
    return min_position, current_patience


@njit
def solve_poisson_sor(lat_grid, b, dx, dy, scaling_factors,
                    omega=1.8, tol=1e-2, max_iter=1000):

    p = np.zeros_like(lat_grid)

    for _ in range(max_iter):
        max_diff = 0.0
        for i in range(1, lat_grid.shape[0]-1):
            for j in range(1, lat_grid.shape[1]-1):

                dx2 = dx**2 * scaling_factors[i, j]**2
                dy2 = dy**2

                p_gs = (
                    (p[i+1,j] + p[i-1,j]) * dy2 +
                    (p[i,j+1] + p[i,j-1]) * dx2 -
                    b[i,j] * dx2 * dy2
                ) / (2*(dy2 + dx2))

                new_val = (1-omega)*p[i,j] + omega*p_gs

                diff = abs(new_val - p[i,j])
                if diff > max_diff:
                    max_diff = diff

                p[i,j] = new_val

        if max_diff < tol:
            break

    return p


def build_poisson_matrix(lat_grid, dx, dy):
    """
    Build the 5-point sparse Laplacian for:
        d2p/dy2 + cos(lat)^2 * d2p/dx2 = b
    with Dirichlet BC (p=0 on boundary).
    Returns scipy CSR matrix of shape (ny*nx, ny*nx).
    """
    assert np.all(np.abs(lat_grid) < 90.0), \
        "build_poisson_matrix: lat_grid must not include the geographic poles (|lat| < 90)"
    ny, nx = lat_grid.shape
    N = ny * nx
    scaling_factors = np.cos(np.radians(lat_grid))
    L = lil_matrix((N, N), dtype=np.float64)
    for i in range(ny):
        for j in range(nx):
            idx = i * nx + j
            dx2 = dx**2 * scaling_factors[i, j]**2
            dy2 = dy**2
            if i == 0 or i == ny-1 or j == 0 or j == nx-1:
                L[idx, idx] = 1.0
                continue
            L[idx, idx] = -2.0 * (1.0/dx2 + 1.0/dy2)
            L[idx, (i-1)*nx + j] = 1.0 / dy2
            L[idx, (i+1)*nx + j] = 1.0 / dy2
            L[idx, i*nx + (j-1)] = 1.0 / dx2
            L[idx, i*nx + (j+1)] = 1.0 / dx2
    return csr_matrix(L)


def get_factorized_solver(lat_grid, dx, dy):
    """
    Build and LU-factorize the Poisson matrix once.
    Returns a callable solve(b) -> p (same shape as lat_grid).
    Call this ONCE before the main loop; reuse for all ensemble members.
    """
    L = build_poisson_matrix(lat_grid, dx, dy)
    _solve = factorized(L)
    def solve(b):
        return _solve(b.ravel()).reshape(lat_grid.shape)
    return solve


class WindFieldSolver:
    
    #######################################################################
    # Get TY wind field solving Poisson eq
    # Presume source term from average relative vort, divergence in TY area
    #######################################################################
    def __init__(self, lat_grid, lon_grid, center_lat, center_lon, vort, div, radius=333, dx=111e3/4, dy=111e3/4, dis_cal_sign = 'y', final_mask = None, tol=1e-2, max_iter = 1000, sparse_solver=None):
        self.lat_grid = lat_grid
        self.lon_grid = lon_grid
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.radius = radius
        self.dx = dx
        self.dy = dy
        self.vort = vort
        self.div = div
        self.dis_cal_sign = dis_cal_sign
        self.final_mask = final_mask
        self.R = 6371  # Earth's radius in kilometers
        self.tol = tol
        self.max_iter = max_iter
        self.sparse_solver = sparse_solver
        
    
    @staticmethod
    @jit(nopython=True)
    def haversine_distance(lat1, lon1, lat2, lon2):
        # Convert decimal degrees to radians
        lat1, lon1 = [lat1, lon1]/180*np.pi
        lat2, lon2 = [lat2, lon2]/180*np.pi
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        distance = 6371 * c
        return distance
    
    
        
    def create_source_term(self):
        # if self.dis_cal_sign == 'y':
        # Create arrays for center latitude and longitude
        center_lat_array = np.ones_like(self.lat_grid) * self.center_lat
        center_lon_array = np.ones_like(self.lon_grid) * self.center_lon

        # Calculate absolute differences in degrees
        lat_diff = np.abs(self.lat_grid - self.center_lat)
        lon_diff = np.abs(self.lon_grid - self.center_lon)
        
        # Create a mask for points within 5 degrees
        within_5_degrees_mask = (lat_diff <= 5) & (lon_diff <= 5)
        
        # Calculate distances using the Haversine formula
        # distances = haversine_distance(center_lat_array, center_lon_array, self.lat_grid, self.lon_grid)
        distances = np.full_like(self.lat_grid, fill_value=np.nan, dtype=np.float64)
        if np.any(within_5_degrees_mask):
            distances[within_5_degrees_mask] = haversine_distance(
                center_lat_array[within_5_degrees_mask], 
                center_lon_array[within_5_degrees_mask], 
                self.lat_grid[within_5_degrees_mask], 
                self.lon_grid[within_5_degrees_mask]
            )
            
        final_mask = distances <= self.radius
            
            
        sf_data = np.zeros_like(self.vort)
        vp_data = np.zeros_like(self.div)
        sf_data[final_mask] = self.vort[final_mask]
        vp_data[final_mask] = self.div[final_mask]
        return sf_data, vp_data, final_mask
        

    def compute_wind_field(self, psi, type='sf'):
        if type == 'vp':
            u = np.gradient(psi, axis=1) / (np.cos(np.radians(self.lat_grid)) * self.dx)
            v = -np.gradient(psi, axis=0) / self.dy
        else:
            u = np.gradient(psi, axis=0) / self.dy
            v = np.gradient(psi, axis=1) / (np.cos(np.radians(self.lat_grid)) * self.dx)
        return u, v

    def solve(self):
        scaling_factors = np.cos(np.radians(self.lat_grid))
        sf_data, vp_data, final_mask = self.create_source_term()
        if self.sparse_solver is not None:
            sf = self.sparse_solver(sf_data)
            vp = self.sparse_solver(vp_data)
        else:
            sf = solve_poisson_sor(self.lat_grid, sf_data, self.dx, self.dy,
                                   scaling_factors, tol=self.tol, max_iter=self.max_iter)
            vp = solve_poisson_sor(self.lat_grid, vp_data, self.dx, self.dy,
                                   scaling_factors, tol=self.tol, max_iter=self.max_iter)
        u_sf, v_sf = self.compute_wind_field(sf, 'sf')
        u_vp, v_vp = self.compute_wind_field(vp, 'vp')
        u = u_sf + u_vp
        v = v_sf + v_vp
        return u, v
    


    

