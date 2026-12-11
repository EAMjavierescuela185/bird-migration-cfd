import numpy as np
import matplotlib.pyplot as plt


class MigrationDomain:
    """
    400 km x 400 km Mid-Atlantic flyway domain (Eastern PA, NJ, DE, MD) on a
    uniform 2D Cartesian mesh with data-grounded flight & wind funneling physics.
    """

    def __init__(self, nx=100, ny=100, lx=400.0, ly=400.0):
        self.nx = nx
        self.ny = ny
        self.lx = lx
        self.ly = ly

        self.dx = lx / (nx - 1)
        self.dy = ly / (ny - 1)

        self.x = np.linspace(0.0, lx, nx)
        self.y = np.linspace(0.0, ly, ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="xy")

        (
            self.is_water,
            self.coast_x,
            self.chesapeake_mask,
            self.ridge_field,
        ) = self._build_geography()

    def _build_geography(self):
        # 1. Atlantic Coastline + Delaware Bay indentation (Cape May just north of y=155 km)
        base_coast = 235.0 + 0.42 * (self.Y - 80.0)
        delaware_bay = -30.0 * np.exp(-((self.Y - 155.0) / 16.0) ** 2)
        coast_x = base_coast + delaware_bay

        dist_to_ocean = coast_x - self.X
        is_ocean = dist_to_ocean < 0.0

        # 2. Chesapeake Bay (forms the Delmarva Peninsula funnel in the south)
        chesapeake_center_x = 165.0 + 0.16 * self.Y
        chesapeake_half_width = 13.0 * np.exp(-np.maximum(self.Y - 165.0, 0.0) / 12.0)
        is_chesapeake = (np.abs(self.X - chesapeake_center_x) < chesapeake_half_width) & (self.Y < 185.0)

        is_water = is_ocean | is_chesapeake

        # 3. Appalachian / Kittatinny Ridge running NE-to-SW across PA (Hawk Mountain)
        ridge_center_x = 45.0 + 0.65 * self.Y
        dist_to_ridge = np.abs(self.X - ridge_center_x)
        ridge_field = np.exp(-(dist_to_ridge / 16.0) ** 2)
        ridge_field[is_water] = 0.0

        return is_water, coast_x, is_chesapeake, ridge_field

    def compute_velocity_field(
        self,
        bird_airspeed=36.0,      # [km/hr] (10.0 m/s: empirical NEXRAD passerine mean)
        heading_deg=222.0,       # [deg] 222 deg = SW autumn mean heading (Horton et al.)
        wind_u=-8.0,             # [km/hr] (~2.2 m/s synoptic Westward wind)
        wind_v=-12.0,            # [km/hr] (~3.3 m/s synoptic Southward wind)
        drift_alpha=0.55,        # Partial crosswind compensation (0.55 = 45% compensation)
        coastal_repulsion=26.0,  # [km/hr] shoreline barrier steering
        ridge_channeling=11.0    # [km/hr] topographic wind & updraft funneling
    ):
        """
        Computes the effective 2D migration velocity field (u_eff, v_eff) [km/hr]
        including terrain-shaped wind funneling along the Appalachian ridge and coast.
        """
        # 1. Active Bird Heading Velocity (Literature-calibrated: ~10 m/s)
        theta = np.deg2rad(heading_deg)
        u_bird = bird_airspeed * np.cos(theta)
        v_bird = bird_airspeed * np.sin(theta)

        # 2. Terrain-Shaped Synoptic Wind Field
        # Base synoptic flow + gentle mesoscale curvature
        u_wind = wind_u * (1.0 + 0.12 * np.cos(np.pi * self.Y / self.ly))
        v_wind = wind_v * (1.0 + 0.12 * np.sin(np.pi * self.X / self.lx))

        # Topographic wind deflection: wind approaching the Kittatinny Ridge
        # channels parallel to the ridge axis (unit tangent: tx = -0.54, ty = -0.84)
        u_wind = u_wind + (-0.54 * 6.0 * self.ridge_field)
        v_wind = v_wind + (-0.84 * 6.0 * self.ridge_field)

        # Sea-breeze / coastal boundary layer convergence along the Atlantic shore
        dist_to_ocean = self.coast_x - self.X
        shore_zone = np.exp(-(dist_to_ocean / 24.0) ** 2)
        u_wind = u_wind - 4.0 * shore_zone

        # Combine bird airspeed + partial wind drift
        u_eff = u_bird + drift_alpha * u_wind
        v_eff = v_bird + drift_alpha * v_wind

        # 3. Behavioral Coastal Avoidance (steers birds inland & SSW along coast)
        u_eff = u_eff - 0.85 * coastal_repulsion * shore_zone
        v_eff = v_eff - 0.25 * coastal_repulsion * shore_zone

        # 4. Chesapeake Bay Shoreline Funneling (concentrates Delmarva migrants)
        chesapeake_center_x = 165.0 + 0.16 * self.Y
        dx_bay = self.X - chesapeake_center_x
        bay_zone = np.exp(-(dx_bay / 18.0) ** 2) * (self.Y < 185.0)
        u_eff = u_eff + 0.65 * coastal_repulsion * np.tanh(dx_bay / 8.0) * bay_zone
        v_eff = v_eff - 0.35 * coastal_repulsion * bay_zone

        # 5. Ridge Updraft Acceleration (birds gain ground speed riding ridge lift)
        u_eff = u_eff - 0.54 * ridge_channeling * self.ridge_field
        v_eff = v_eff - 0.84 * ridge_channeling * self.ridge_field

        return u_eff, v_eff, u_wind, v_wind

    def initial_density(self):
        """Dusk takeoff density rho(x, y, t=0) [birds/km^2] over forested stopovers."""
        poconos = 130.0 * np.exp(-((self.X - 235.0) ** 2 / (2 * 30.0**2) + (self.Y - 350.0) ** 2 / (2 * 26.0**2)))
        central_pa = 115.0 * np.exp(-((self.X - 160.0) ** 2 / (2 * 36.0**2) + (self.Y - 300.0) ** 2 / (2 * 32.0**2)))
        pine_barrens = 100.0 * np.exp(-((self.X - 300.0) ** 2 / (2 * 18.0**2) + (self.Y - 285.0) ** 2 / (2 * 22.0**2)))

        rho0 = poconos + central_pa + pine_barrens
        rho0[self.is_water] = 0.0
        return rho0

    def plot_landmarks(self, ax):
        landmarks = {
            "Philadelphia": (235, 215),
            "Hawk Mtn": (180, 260),
            "Cape May": (262, 165),
            "Delmarva\nPeninsula": (212, 95),
        }
        for name, (lx, ly) in landmarks.items():
            ax.plot(lx, ly, "ko", markersize=4)
            ax.text(lx + 4, ly + 3, name, fontsize=8, fontweight="bold", color="#1a1a1a")