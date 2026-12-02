#pragma once

#include "DroneAction.h"
#include "DroneState.h"

namespace drone_learning
{
	class DroneSimulator
	{
	public:
		struct Configuration
		{
			float fixedDeltaTime = 1.0f / 60.0f;
			float hoverThrottle = 0.5f;
			float verticalAcceleration = 8.0f;
			float lateralAcceleration = 6.0f;
			float yawRate = 2.0f;
		};

		DroneSimulator();
		explicit DroneSimulator(Configuration configuration);

		void Reset(const DroneState& initialState = DroneState{});
		const DroneState& Step(DroneAction action);

		const DroneState& GetState() const;
		const Configuration& GetConfiguration() const;

	private:
		Configuration m_configuration;
		DroneState m_state;
	};
}
