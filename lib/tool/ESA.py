# ==================== Packages ====================
# Standard library
import os
from typing import Tuple, Union

# Third-party
import numpy as np
from metpy.calc import lat_lon_grid_deltas, potential_temperature
from metpy.calc import potential_vorticity_baroclinic as pv_bc
from metpy.units import units
# ==================================================

##############################################################
# Code to Ensemble Sensitivity Analysis (ESA)
# This code is used to calculate ESA on the Pangu-Weather system.
# Variable: z, q, t, u, v, TPW, Potential Vorticity
##############################################################

upper_dict = {'z':0, 'q':1, 't':2, 'u':3, 'v':4}


def calculate_potential_vorticity(temperature, pressure, u_wind, v_wind, lat_grid, lon_grid):
    """
    Calculate potential vorticity using MetPy's baroclinic potential vorticity function.

    Returns:
    - Potential vorticity (pint.Quantity)
    """
    # 1. Convert all inputs to pint.Quantity with correct units
    temperature_q = temperature * units.K
    pressure_q = (pressure * units.hPa).to(units.Pa) # Convert hPa to Pa
    u_wind_q = u_wind * units.m / units.s
    v_wind_q = v_wind * units.m / units.s
    lat_grid_q = lat_grid * units.degrees
    lon_grid_q = lon_grid * units.degrees

    # 2. Calculate potential temperature (theta)
    theta = potential_temperature(pressure_q, temperature_q)

    # 3. Calculate dx and dy from the 2D lat/lon grids
    dx_grid_2d, dy_grid_2d = lat_lon_grid_deltas(lon_grid_q, lat_grid_q)

    # --- REVISED: Expand dx_grid and dy_grid to 3D ---
    # Assuming the 3D data shape is (level, latitude, longitude)
    # Add a new axis at the beginning (for the level dimension)
    dx_grid = dx_grid_2d[np.newaxis, :, :]
    dy_grid = dy_grid_2d[np.newaxis, :, :]

    num_levels = temperature_q.shape[0] # Assuming level is the first dimension
    dx_grid = np.broadcast_to(dx_grid, (temperature_q.shape[0], *dx_grid_2d.shape))
    dy_grid = np.broadcast_to(dy_grid, (temperature_q.shape[0], *dy_grid_2d.shape))
    # ---------------------------------------------------

    # 4. Calculate potential vorticity
    pv = pv_bc(
        potential_temperature=theta,
        pressure=pressure_q,
        u=u_wind_q,
        v=v_wind_q,
        dx=dx_grid, # Use the 3D dx_grid
        dy=dy_grid, # Use the 3D dy_grid
        latitude=lat_grid_q, # Latitude is used for Coriolis, can remain 2D or 3D
        # --- ADDED: Explicitly define the dimension indices ---
        # Assuming your 3D data is (level, latitude, longitude)
        vertical_dim=0, # Index for level dimension
        y_dim=1,        # Index for latitude dimension
        x_dim=2         # Index for longitude dimension
        # ---------------------------------------------------
    )

    return pv


# Bring data from ensemble members
def process_ens(input_data_dir: str, ens: Union[str, int], predict_interval: str,
                pres_array: np.ndarray = None, lon_grid: np.ndarray = None, lat_grid: np.ndarray = None,
                level: Union[int, float, list, np.ndarray] = 850) -> Tuple[np.ndarray, np.ndarray]:
    upper = np.load(os.path.join(
        f'{input_data_dir}/{ens}/upper/{predict_interval}h.npy',
    ),mmap_mode='r').astype(np.float32)
    # unit conversion of z and q
    upper[upper_dict['z']] /= 9.80665
    upper[upper_dict['q']] *= 1000

    # extract variables by level
    if isinstance(level, (int, float)):
        level = [level]
    level = np.array(level, dtype=np.float32)
    level_idx = [np.where(pres_array == lv)[0][0] for lv in level]
    upper_part_level = upper[:, level_idx, :, :]  # Extract variables at requested levels


    # integrate q
    q_all = upper[upper_dict['q'], :]
    q_col = np.trapezoid(q_all[::-1], x=pres_array[::-1], axis=0)/9.80665/10  # reverse the pressure axis (integrate from high to low pressure)


    pv = calculate_potential_vorticity(
    temperature=upper[upper_dict['t']],
    pressure=np.broadcast_to(pres_array[:, np.newaxis, np.newaxis], upper[upper_dict['t']].shape),
    u_wind=upper[upper_dict['u']],
    v_wind=upper[upper_dict['v']],
    lat_grid=lat_grid,
    lon_grid=lon_grid
    )

    return upper_part_level, q_col, pv

