#include "DroneSimulator.h"

namespace drone_learning
{
	DroneSimulator::DroneSimulator()
		: DroneSimulator(Configuration{})
	{
	}

	DroneSimulator::DroneSimulator(Configuration configuration)
		: m_configuration(configuration)
	{
		Reset();
	}

	void DroneSimulator::Reset(const DroneState& initialState)
	{
		m_state = initialState;
	}

	const DroneState& DroneSimulator::Step(DroneAction action)
	{
		action.Clamp();

		const float dt = m_configuration.fixedDeltaTime;
		const float throttleOffset = action.throttle - m_configuration.hoverThrottle;

		m_state.velocity.x += action.roll * m_configuration.lateralAcceleration * dt;
		m_state.velocity.y += throttleOffset * m_configuration.verticalAcceleration * dt;
		m_state.velocity.z += action.pitch * m_configuration.lateralAcceleration * dt;
		m_state.orientation.y += action.yaw * m_configuration.yawRate * dt;

		m_state.position.x += m_state.velocity.x * dt;
		m_state.position.y += m_state.velocity.y * dt;
		m_state.position.z += m_state.velocity.z * dt;
		m_state.timestamp += dt;

		// Keep the first prototype above a simple ground plane.
		if (m_state.position.y < 0.0f)
		{
			m_state.position.y = 0.0f;
			if (m_state.velocity.y < 0.0f)
			{
				m_state.velocity.y = 0.0f;
			}
		}

		return m_state;
	}

	const DroneState& DroneSimulator::GetState() const
	{
		return m_state;
	}

	const DroneSimulator::Configuration& DroneSimulator::GetConfiguration() const
	{
		return m_configuration;
	}
}
