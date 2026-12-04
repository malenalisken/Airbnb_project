# --------------------------------------------------
# CHAT COMPONENTS
# --------------------------------------------------

header = widgets.HTML()

history = widgets.Output(
    layout=widgets.Layout(
        border="1px solid #ddd",
        height="350px",
        overflow="auto",
        padding="12px"
    )
)

message_box = widgets.Textarea(
    placeholder="Skriv spørsmålet ditt her...",
    layout=widgets.Layout(
        width="100%",
        height="75px"
    )
)

send_button = widgets.Button(
    description="Send melding",
    button_style="primary",
    icon="paper-plane"
)

status = widgets.HTML()

messages = []
chat = None
launched = False


# --------------------------------------------------
# UPDATE TEXT AND LANGUAGE
# --------------------------------------------------

def update_labels():

    norwegian = language.value == "no"

    language.description = (
        "Språk:" if norwegian else "Language:"
    )

    role.description = (
        "Rolle:" if norwegian else "Role:"
    )

    send_button.description = (
        "Send melding" if norwegian else "Send message"
    )

    message_box.placeholder = (
        "Skriv spørsmålet ditt her..."
        if norwegian else
        "Type your question here..."
    )

    subtitle = (
        "Spør om Airbnb-priser eller sammenlign bydeler i Oslo."
        if norwegian else
        "Ask about Airbnb prices or compare Oslo neighbourhoods."
    )

    header.value = f"""
    <div style="
        background:#243b53;
        color:white;
        padding:18px;
        border-radius:12px;
    ">
        <h2 style="color:white;margin:0">
            🏠 Airbnb Price Assistant – Oslo
        </h2>
        <p style="color:#dbeafe;margin:8px 0 0">
            {subtitle}
        </p>
    </div>
    """

                answer = (
                    "Gemini returnerte et funksjonskall som ikke ble "
                    f"behandlet: {call_names}. Kontroller funksjonsintegrasjonen."
                    if norwegian else
                    "Gemini returned an unhandled function call: "
                    f"{call_names}. Check the function integration."
                )
            else:
                answer = (
                    "Jeg mottok et tomt svar fra Gemini. Prøv igjen. "
                    "Hvis problemet fortsetter, kontroller API- og modelltilgangen."
                    if norwegian else
                    "Gemini returned an empty response. Please try again. "
                    "If the problem continues, check API and model access."
                )

        messages.append(("assistant", answer))

    except Exception as error:

        error_code = getattr(error, "code", None)
        error_text = str(error)

        if error_code == 429 or "429" in error_text:

            answer = (
                "Gemini har nådd API-kvoten. "
                "Vent til Google tillater nye forespørsler, "
                "og prøv igjen."
                if norwegian else
                "Gemini has reached its API quota. "
                "Please wait until Google allows new requests."
            )

        elif error_code == 503 or "503" in error_text:

            answer = (
                "Gemini er midlertidig utilgjengelig. "
                "Prøv igjen om litt."
                if norwegian else
                "Gemini is temporarily unavailable. "
                "Please try again shortly."
            )

        else:

            answer = (
                "Noe gikk galt. Prøv igjen om litt."
                if norwegian else
                "Something went wrong. Please try again shortly."
            )

        messages.append(("assistant", answer))

    finally:

        send_button.disabled = False
        message_box.disabled = False

        status.value = ""

        show_messages()


# --------------------------------------------------
# LAUNCH CHAT INTERFACE
# --------------------------------------------------

def launch_chat():

    global launched

    if launched:
        print("Chatten er allerede startet.")
        return

    language.observe(
        change_language,
        names="value"
    )

    role.observe(
        reset_chat,
        names="value"
    )

    send_button.on_click(send_message)

    reset_chat()

    display(
        widgets.VBox(
            [
                header,
                widgets.HBox([language, role]),
                history,
                status,
                message_box,
                send_button
            ],
            layout=widgets.Layout(width="90%")
        )
    )

    launched = True




