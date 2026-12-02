#include "DroneSensorModel.h"

namespace drone_learning
{
	DroneObservation DroneSensorModel::Observe(const DroneState& state) const
	{
		DroneObservation observation;
		observation.position = state.position;
		observation.velocity = state.velocity;
		observation.orientation = state.orientation;
		observation.timestamp = state.timestamp;
		return observation;
	}
}
