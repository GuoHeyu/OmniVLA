import numpy as np
import matplotlib.pyplot as plt

# right and down space map for each antenna
ant_space_map = np.array(
[[1,1],
    [1,2],
    [1,0],
    [0,2],
    [2,2],
    [2,3],
    [2,1],
    [1,3]]
)
plt.scatter(ant_space_map[:, 0], ant_space_map[:, 1], marker='o')
for ant_idx in range(ant_space_map.shape[0]):
    plt.text(ant_space_map[ant_idx, 0], ant_space_map[ant_idx, 1], str(ant_idx), fontsize=9, ha='right', va='bottom')
plt.xlabel('Right Space (m)')
plt.ylabel('Down Space (m)')
plt.title('Antenna Space Map')
plt.grid()
plt.axis('equal')
plt.show()
exit(0)
