#pragma once

#include "DroneInputAdapter.h"

#include <cstdint>
#include <string>

struct _SDL_GameController;
struct _SDL_Joystick;

namespace drone_learning
{
	struct SDLControllerSample
	{
		RawControllerInput rawInput;
		float leftTrigger = 0.0f;
		float rightTrigger = 0.0f;
		std::uint32_t joystickIndex = 0;
		std::string name;
		bool mapped = false;
		int axisCount = 0;
	};

	class SDLController
	{
	public:
		SDLController();
		~SDLController();
		SDLController(const SDLController&) = delete;
		SDLController& operator=(const SDLController&) = delete;

		bool IsReady() const;
		const std::string& Error() const;
		int JoystickCount() const;
		bool PollFirstConnected(SDLControllerSample& sample);

	private:
		bool OpenFirstController();
		bool OpenFirstJoystick();
		static float NormalizeStick(std::int16_t value, std::int16_t deadzone);
		static float NormalizeTrigger(std::int16_t value);

		_SDL_GameController* m_controller = nullptr;
		_SDL_Joystick* m_joystick = nullptr;
		std::uint32_t m_joystickIndex = 0;
		std::string m_name;
		std::string m_error;
		bool m_ready = false;
	};
}
