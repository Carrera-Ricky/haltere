#include "SDLController.h"

#include <SDL.h>

#include <algorithm>
#include <cmath>

namespace drone_learning
{
	SDLController::SDLController()
	{
		if (SDL_Init(SDL_INIT_GAMECONTROLLER | SDL_INIT_JOYSTICK | SDL_INIT_EVENTS) != 0)
		{
			m_error = SDL_GetError();
			return;
		}
		m_ready = true;
		OpenFirstController();
	}

	SDLController::~SDLController()
	{
		if (m_controller != nullptr)
		{
			SDL_GameControllerClose(m_controller);
		}
		if (m_joystick != nullptr)
		{
			SDL_JoystickClose(m_joystick);
		}
		if (m_ready)
		{
			SDL_Quit();
		}
	}

	bool SDLController::IsReady() const { return m_ready; }

	const std::string& SDLController::Error() const { return m_error; }

	int SDLController::JoystickCount() const
	{
		return m_ready ? SDL_NumJoysticks() : 0;
	}

	float SDLController::NormalizeStick(std::int16_t value, std::int16_t deadzone)
	{
		const float magnitude = static_cast<float>(std::abs(value));
		const float deadzoneValue = static_cast<float>(deadzone);
		if (magnitude <= deadzoneValue)
		{
			return 0.0f;
		}
		const float availableRange = 32767.0f - deadzoneValue;
		const float normalizedMagnitude = (magnitude - deadzoneValue) / availableRange;
		const float sign = value < 0 ? -1.0f : 1.0f;
		return std::clamp(sign * normalizedMagnitude, -1.0f, 1.0f);
	}

	float SDLController::NormalizeTrigger(std::int16_t value)
	{
		return std::clamp(static_cast<float>(value) / 32767.0f, 0.0f, 1.0f);
	}

	bool SDLController::OpenFirstController()
	{
		if (!m_ready)
		{
			return false;
		}
		for (int index = 0; index < SDL_NumJoysticks(); ++index)
		{
			if (!SDL_IsGameController(index))
			{
				continue;
			}
			m_controller = SDL_GameControllerOpen(index);
			if (m_controller != nullptr)
			{
				m_joystickIndex = static_cast<std::uint32_t>(index);
				const char* name = SDL_GameControllerName(m_controller);
				m_name = name == nullptr ? "SDL controller" : name;
				return true;
			}
		}
		return OpenFirstJoystick();
	}

	bool SDLController::OpenFirstJoystick()
	{
		if (!m_ready || SDL_NumJoysticks() <= 0)
		{
			return false;
		}
		for (int index = 0; index < SDL_NumJoysticks(); ++index)
		{
			m_joystick = SDL_JoystickOpen(index);
			if (m_joystick != nullptr)
			{
				m_joystickIndex = static_cast<std::uint32_t>(index);
				const char* name = SDL_JoystickName(m_joystick);
				m_name = name == nullptr ? "SDL joystick" : name;
				return true;
			}
		}
		return false;
	}

	bool SDLController::PollFirstConnected(SDLControllerSample& sample)
	{
		if (!m_ready)
		{
			return false;
		}
		SDL_PumpEvents();
		if (m_controller == nullptr && m_joystick == nullptr && !OpenFirstController())
		{
			return false;
		}

		if (m_controller != nullptr)
		{
			const auto axis = [this](SDL_GameControllerAxis which) {
				return SDL_GameControllerGetAxis(m_controller, which);
			};
			sample.rawInput.roll = NormalizeStick(axis(SDL_CONTROLLER_AXIS_RIGHTX), 7849);
			sample.rawInput.pitch = NormalizeStick(axis(SDL_CONTROLLER_AXIS_RIGHTY), 8689);
			sample.rawInput.yaw = NormalizeStick(axis(SDL_CONTROLLER_AXIS_LEFTX), 7849);
			sample.rawInput.throttle = NormalizeStick(axis(SDL_CONTROLLER_AXIS_LEFTY), 7849);
			sample.leftTrigger = NormalizeTrigger(axis(SDL_CONTROLLER_AXIS_TRIGGERLEFT));
			sample.rightTrigger = NormalizeTrigger(axis(SDL_CONTROLLER_AXIS_TRIGGERRIGHT));
			sample.mapped = true;
			sample.axisCount = SDL_JoystickNumAxes(SDL_GameControllerGetJoystick(m_controller));
		}
		else
		{
			// Raw SDL fallback: expose the common physical ordering so we can
			// diagnose devices that lack an SDL GameController mapping.
			const int axisCount = SDL_JoystickNumAxes(m_joystick);
			const auto rawAxis = [this](int index) {
				return SDL_JoystickGetAxis(m_joystick, index);
			};
			sample.rawInput.yaw = axisCount > 0 ? NormalizeStick(rawAxis(0), 7849) : 0.0f;
			sample.rawInput.throttle = axisCount > 1 ? NormalizeStick(rawAxis(1), 7849) : 0.0f;
			sample.rawInput.roll = axisCount > 2 ? NormalizeStick(rawAxis(2), 7849) : 0.0f;
			sample.rawInput.pitch = axisCount > 3 ? NormalizeStick(rawAxis(3), 8689) : 0.0f;
			sample.leftTrigger = axisCount > 4 ? NormalizeTrigger(rawAxis(4)) : 0.0f;
			sample.rightTrigger = axisCount > 5 ? NormalizeTrigger(rawAxis(5)) : 0.0f;
			sample.mapped = false;
			sample.axisCount = axisCount;
		}
		sample.joystickIndex = m_joystickIndex;
		sample.name = m_name;
		return true;
	}
}
