#include "XInputController.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <Xinput.h>

#include <algorithm>
#include <cmath>

namespace drone_learning
{
	float XInputController::NormalizeStick(
		std::int16_t value,
		std::int16_t deadzone)
	{
		const float magnitude = static_cast<float>(std::abs(value));
		const float deadzoneValue = static_cast<float>(deadzone);
		if (magnitude <= deadzoneValue)
		{
			return 0.0f;
		}

		const float availableRange = 32767.0f - deadzoneValue;
		const float normalizedMagnitude =
			(magnitude - deadzoneValue) / availableRange;
		const float sign = value < 0 ? -1.0f : 1.0f;
		return std::clamp(sign * normalizedMagnitude, -1.0f, 1.0f);
	}

	bool XInputController::Poll(
		std::uint32_t controllerIndex,
		ControllerSample& sample) const
	{
		XINPUT_STATE state{};
		if (XInputGetState(controllerIndex, &state) != 0)
		{
			return false;
		}

		constexpr std::int16_t stickDeadzone = XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE;
		sample.rawInput.roll = NormalizeStick(
			state.Gamepad.sThumbRX,
			XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE);
		sample.rawInput.pitch = NormalizeStick(
			state.Gamepad.sThumbRY,
			XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE);
		sample.rawInput.yaw = NormalizeStick(
			state.Gamepad.sThumbLX,
			stickDeadzone);
		sample.rawInput.throttle = NormalizeStick(
			state.Gamepad.sThumbLY,
			stickDeadzone);
		sample.leftTrigger =
			static_cast<float>(state.Gamepad.bLeftTrigger) / 255.0f;
		sample.rightTrigger =
			static_cast<float>(state.Gamepad.bRightTrigger) / 255.0f;
		return true;
	}

	bool XInputController::PollFirstConnected(
		std::uint32_t& controllerIndex,
		ControllerSample& sample) const
	{
		for (std::uint32_t index = 0; index < XUSER_MAX_COUNT; ++index)
		{
			if (Poll(index, sample))
			{
				controllerIndex = index;
				return true;
			}
		}
		return false;
	}
}
